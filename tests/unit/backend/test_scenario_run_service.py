# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for ScenarioRunService.
"""

import asyncio
import logging
import threading
import uuid
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

import pyrit.backend.services.scenario_configuration_resolver as _resolver_mod
import pyrit.backend.services.scenario_progress_read_model as _progress_mod
import pyrit.backend.services.scenario_run_service as _svc_mod
from pyrit.auth import caller_principal_scope, get_caller_principal
from pyrit.backend.services import ScenarioRunService
from pyrit.backend.services.scenario_progress_read_model import ScenarioPlanLookup, ScenarioProgressReadModel
from pyrit.backend.services.scenario_run_service import SavedEntryLaunchConflictError, ScenarioRunConflictError
from pyrit.common.utils import to_sha256
from pyrit.converter import Base64Converter, Converter, ROT13Converter
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import (
    AttackResultKeysetCursor,
    AzureSQLMemory,
    ScenarioHistoryAggregate,
    ScenarioHistoryRunRecord,
    ScenarioRunStateRecord,
    SQLiteMemory,
)
from pyrit.memory.memory_models import ScenarioIdentifierEntry, ScenarioResultEntry
from pyrit.models import (
    DEFAULT_FINDING_FIELDS,
    SCENARIO_RUN_PLAN_METADATA_KEY,
    SCENARIO_SUITE_EXECUTION_METADATA_KEY,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    AttackTechniqueIdentifier,
    ComponentIdentifier,
    CoPyRITAgentConversation,
    FindingField,
    FindingFields,
    MessagePiece,
    Operation,
    RetryEvent,
    ScenarioAttackResultDelta,
    ScenarioDatasetOptions,
    ScenarioDatasetPreparation,
    ScenarioDatasetRequest,
    ScenarioIdentifier,
    ScenarioObjectiveScorerMetrics,
    ScenarioProgressResult,
    ScenarioProgressScore,
    ScenarioResult,
    ScenarioRunExecutionToken,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanSeedGroup,
    ScenarioRunState,
    ScenarioTechniqueSummary,
    ScoreStatus,
    SeedObjective,
    config_hash,
)
from pyrit.models.catalog import RegistryEntryOrigin, RunScenarioRequest
from pyrit.prompt_target import TargetCapabilities, TextTarget
from pyrit.registry import (
    AttackTechniqueRegistry,
    ConverterRegistry,
    ScenarioMetadata,
    ScenarioRegistry,
    TargetRegistry,
    owner_metadata,
)
from pyrit.registry.instance_registry import (
    SAVED_ENTRY_METADATA_KEY,
    SavedEntryReplacementError,
    registry_entry_origin,
)
from pyrit.scenario import (
    AttackTechniqueFactory,
    DatasetSource,
    IncompatibleTechniquePolicy,
    Scenario,
    ScenarioTechnique,
)
from pyrit.scenario.core import (
    DatasetAttackConfiguration,
    DatasetConfiguration,
    get_default_adversarial_target,
)
from pyrit.scenario.core.dataset_overrides import apply_dataset_overrides
from pyrit.scenario.scenarios.airt import Jailbreak, Scam
from pyrit.setup.finding_fields import get_active_finding_fields
from pyrit.setup.initializers import ConverterInitializer, FindingsInitializer, ToolsInitializer
from pyrit.setup.pyrit_initializer import PyRITInitializer
from unit.async_utils import (
    TEST_WATCHDOG_SECONDS,
    drain_tasks_async,
    settle_tasks_async,
    wait_for_completion_async,
    wait_for_event_async,
)
from unit.mocks import (
    MockPromptTarget,
    get_mock_target_identifier,
    make_scenario_result,
    make_sequential_attack_results,
    make_technique_class,
    save_agent_conversation_async,
)

if TYPE_CHECKING:
    from pyrit.prompt_target import PromptTarget


def _apply_mapped_datasets(registries: dict[str, Any]) -> DatasetAttackConfiguration:
    call = registries["scenario_registry"].create_and_initialize_async.await_args
    assert "dataset_config" not in call.kwargs
    return apply_dataset_overrides(
        config=registries["scenario_instance"]._default_dataset_config,
        request=call.kwargs.get("dataset_overrides", ScenarioDatasetRequest()),
        options=ScenarioDatasetOptions(),
    )


class _StubTechnique(ScenarioTechnique):
    """Minimal concrete ScenarioTechnique used to exercise converter-token parsing."""

    ALL = ("all", {"all"})
    EASY = ("easy", {"easy"})
    ROLE_PLAY = ("role_play", {"easy"})
    SINGLE_TURN = ("single_turn", {"easy"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all", "easy"}


def _patch_converter_registry(instances: dict[str, Any]):
    """Patch the converter registry singleton so ``.instances`` reflects ``instances``."""
    reg = MagicMock()
    reg.instances.get.side_effect = lambda name: instances.get(name)
    reg.instances.get_names.return_value = list(instances.keys())
    return patch.object(ConverterRegistry, "get_registry_singleton", return_value=reg)


_REGISTRY_PATCH_BASE = "pyrit.registry"
_MEMORY_PATCH = "pyrit.memory.CentralMemory.get_memory_instance"


@pytest.mark.usefixtures("patch_central_database")
async def test_missing_operation_rejected_before_initializers_async(sqlite_instance) -> None:
    service = ScenarioRunService()
    with patch.object(service, "_run_initializers_async", new_callable=AsyncMock) as initialize:
        try:
            with pytest.raises(LookupError, match="Operation"):
                await service.start_run_async(
                    request=RunScenarioRequest(scenario_name="test", target_name="target", operation_id=uuid.uuid4())
                )
            initialize.assert_not_awaited()
            assert await sqlite_instance.get_scenario_results_async() == []
        finally:
            await service.close_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_prepended_agent_conversation_is_rejected_before_initializers_async(
    sqlite_instance: SQLiteMemory,
) -> None:
    conversation = CoPyRITAgentConversation(title="Which targets?")
    conversation_id = str(conversation.id)
    await save_agent_conversation_async(
        memory=sqlite_instance,
        conversation=conversation,
        messages=[
            MessagePiece(role="user", original_value=conversation.title, conversation_id=conversation_id).to_message()
        ],
    )
    service = ScenarioRunService()
    with patch.object(service, "_run_initializers_async", new_callable=AsyncMock) as initialize:
        try:
            with pytest.raises(ValueError, match="agent conversation"):
                await service.start_run_async(
                    request=RunScenarioRequest(
                        scenario_name="technique.execute",
                        target_name="target",
                        scenario_params={"objective": "x", "prepended_conversation_id": conversation_id},
                    )
                )
            initialize.assert_not_awaited()
            assert await sqlite_instance.get_scenario_results_async() == []
        finally:
            await service.close_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("conversation_id", ["library-history", "ede2527e-9d94-4dda-bf3a-bfed7b15ebc0"])
async def test_standalone_history_is_accepted_for_scan_preparation_async(
    sqlite_instance: SQLiteMemory, conversation_id: str
) -> None:
    await sqlite_instance.add_message_to_memory_async(
        request=MessagePiece(role="user", original_value="History", conversation_id=conversation_id).to_message()
    )
    service = ScenarioRunService()
    request = RunScenarioRequest(
        scenario_name="technique.execute",
        target_name="target",
        scenario_params={"objective": "x", "prepended_conversation_id": conversation_id},
    )
    try:
        with (
            patch.object(service, "_prepare_run_async", new_callable=AsyncMock) as prepare,
            patch.object(service, "_schedule_prepared_run_async", new_callable=AsyncMock) as schedule,
        ):
            await service.start_run_async(request=request)
            assert prepare.await_args.kwargs["request"].scenario_params == request.scenario_params
            schedule.assert_awaited_once()
    finally:
        await service.close_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("invalid_field", ["scenario_identifier", "scenario_run_state"])
async def test_invalid_persisted_header_blocks_execution_async(
    *, sqlite_instance: SQLiteMemory, invalid_field: str
) -> None:
    stored = make_scenario_result(objective_target_identifier=get_mock_target_identifier(), attack_results={})
    entry = ScenarioResultEntry(entry=stored)
    identifier = ScenarioIdentifierEntry.from_domain_model(stored.scenario_identifier)
    if invalid_field == "scenario_identifier":
        identifier.identifier_json = {"class_name": 123}
    else:
        entry.scenario_run_state = "invalid-state"
    with sqlite_instance._get_session() as session:
        session.add_all([identifier, entry])
        session.commit()
    scenario = MagicMock(spec=Scenario)
    scenario._scenario_result_id = str(stored.id)
    service = ScenarioRunService()
    try:
        with (
            patch.object(service, "_prepare_run_async", return_value=_svc_mod._PreparedRun(scenario=scenario)),
            patch.object(service, "_enqueue_run_async", new_callable=AsyncMock) as enqueue,
            pytest.raises(ValueError),
        ):
            await service.start_run_async(request=_make_request())
        enqueue.assert_not_awaited()
        scenario.run_async.assert_not_awaited()
    finally:
        await service.close_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("explicit_id", [False, True])
async def test_fresh_run_keeps_deprecated_name_unless_an_id_is_given_async(sqlite_instance, explicit_id: bool) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Engagement"))
    service = ScenarioRunService()
    labels = {"operation": "engagement", "team": "red"}
    try:
        request = await service._validate_run_operation_async(
            request=RunScenarioRequest(
                scenario_name="test",
                target_name="target",
                labels=labels,
                operation_id=operation.id if explicit_id else None,
            )
        )
    finally:
        await service.close_async()
    # The scenario resolves a remaining name when it initializes.
    expected = (operation.id, {"team": "red"}) if explicit_id else (None, labels)
    assert (request.operation_id, request.labels) == expected


@pytest.mark.usefixtures("patch_central_database")
async def test_list_runs_filters_by_id_and_shows_current_operation_name_async(sqlite_instance) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Engagement"))
    target = get_mock_target_identifier()
    linked = make_scenario_result(scenario_name="Linked", objective_target_identifier=target, attack_results={})
    linked.operation_id = operation.id
    legacy = make_scenario_result(
        scenario_name="Legacy", objective_target_identifier=target, attack_results={}, labels={"operation": "Old"}
    )
    with sqlite_instance._get_session() as session:
        # Write the rows directly so the legacy label stays as stored, with the identifier rows they link.
        for identifier in (
            linked.objective_target_identifier,
            linked.scenario_identifier,
            legacy.scenario_identifier,
        ):
            sqlite_instance._persist_identifier(session=session, identifier=identifier)
        session.add_all([ScenarioResultEntry(entry=result) for result in (linked, legacy)])
        session.commit()
    service = ScenarioRunService()
    try:
        filtered = await service.list_runs_async(operation_ids=[operation.id])
        everything = await service.list_runs_async()
    finally:
        await service.close_async()
    assert [(run.operation_id, run.operation_name) for run in filtered.items] == [(operation.id, "Engagement")]
    assert {run.scenario_result_id: run.operation_name for run in everything.items} == {
        str(linked.id): "Engagement",
        str(legacy.id): "Old",
    }


@pytest.fixture(autouse=True)
def clear_service_cache():
    """Clear the singleton instance between tests."""
    _svc_mod._service_instance = None
    yield
    _svc_mod._service_instance = None


def test_get_scenario_run_service_logs_unavailable_backend(caplog: pytest.LogCaptureFixture) -> None:
    with (
        patch.dict("sys.modules", {"pyrit.backend.main": None}),
        patch.object(_svc_mod, "ScenarioRunService", autospec=True) as service_type,
        caplog.at_level(logging.DEBUG, logger=_svc_mod.__name__),
    ):
        service = _svc_mod.get_scenario_run_service()
        assert _svc_mod.get_scenario_run_service() is service

    assert service is service_type.return_value
    service_type.assert_called_once()
    assert service_type.call_args.kwargs == {"max_concurrent_runs": _svc_mod._DEFAULT_MAX_CONCURRENT_RUNS}
    records = [record for record in caplog.records if record.name == _svc_mod.__name__]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG
    assert "Could not read max_concurrent_scenario_runs" in records[0].getMessage()
    assert records[0].exc_info is not None
    assert isinstance(records[0].exc_info[1], ModuleNotFoundError)


async def test_has_active_work_covers_scheduler_owned_work(patch_central_database: MagicMock) -> None:
    service = ScenarioRunService()
    assert not service.has_active_work()

    service._active_scenario_result_id = "active"
    assert service.has_active_work()
    service._active_scenario_result_id = None

    service._queued_runs.append(MagicMock())
    assert service.has_active_work()
    service._queued_runs.clear()

    async def prepare_async() -> _svc_mod._PreparedRun:
        return _svc_mod._PreparedRun(scenario=MagicMock(spec=Scenario))

    preparation = asyncio.create_task(prepare_async())
    service._preparations.add(preparation)
    assert service.has_active_work()
    service._preparations.clear()
    await preparation

    handoff = asyncio.create_task(asyncio.sleep(0))
    service._handoff_retry_tasks.add(handoff)
    assert service.has_active_work()
    service._handoff_retry_tasks.clear()
    await handoff

    cleanup = asyncio.create_task(asyncio.sleep(0))
    service._abandoned_prepare_tasks.add(cleanup)
    assert service.has_active_work()
    with pytest.raises(RuntimeError, match="not drained"):
        await service.close_async()
    service._abandoned_prepare_tasks.clear()
    await cleanup

    async with service._launch_lock:
        assert service.has_active_work()

    assert not service.has_active_work()
    await service.close_async()


@pytest.fixture
def converter_registry() -> Iterator[ConverterRegistry]:
    ConverterRegistry.reset_registry_singleton()
    yield ConverterRegistry.get_registry_singleton()
    ConverterRegistry.reset_registry_singleton()


class _LaunchScript:
    """A launch script that registers one converter, optionally swallowing or wrapping errors."""

    def __init__(self, *, name: str, swallow: bool = False, wrap: bool = False, replace: bool = True) -> None:
        self._name = name
        self._swallow = swallow
        self._wrap = wrap
        self._replace = replace

    async def initialize_async(self) -> None:
        registry = ConverterRegistry.get_registry_singleton()
        try:
            registry.instances.register(Base64Converter(), name=self._name, replace=self._replace)
        except Exception as error:
            if self._wrap:
                raise ValueError("The launch script failed.") from error
            if not self._swallow:
                raise


class _CallerRecordingScript:
    def __init__(self) -> None:
        self.callers: list[str | None] = []

    async def initialize_async(self) -> None:
        self.callers.append(get_caller_principal())


@pytest.mark.usefixtures("patch_central_database")
async def test_run_initializers_run_as_the_server_not_the_requesting_caller_async() -> None:
    """Per-run setup code sees only shared entries, so it can't build a shared component on a private one."""
    script = _CallerRecordingScript()

    with caller_principal_scope("alice"):
        await _run_launch_scripts_async({"recording": script})

    assert script.callers == [None]


async def _run_launch_scripts_async(scripts: dict[str, Any]) -> None:
    initializers = MagicMock()
    initializers.create_and_configure.side_effect = lambda name, initializer_params=None: scripts[name]
    with patch(f"{_REGISTRY_PATCH_BASE}.InitializerRegistry.get_registry_singleton", return_value=initializers):
        await ScenarioRunService()._run_initializers_async(request=_make_request(initializers=list(scripts)))


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "script",
    [
        ConverterInitializer(),
        _LaunchScript(name="rot13"),
        _LaunchScript(name="rot13", swallow=True),
        _LaunchScript(name="rot13", wrap=True),
    ],
)
async def test_launch_scripts_cannot_replace_a_saved_entry_async(
    converter_registry: ConverterRegistry, script: Any
) -> None:
    saved = ROT13Converter()
    converter_registry.instances.register(saved, name="rot13", metadata={SAVED_ENTRY_METADATA_KEY: "converters"})

    with pytest.raises(SavedEntryLaunchConflictError, match="'converters' would replace the saved converter 'rot13'"):
        await _run_launch_scripts_async({"converters": script})

    assert converter_registry.instances.get("rot13") is saved


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("saved_name", "saved_tags"), [("role_play_tool_calls", []), ("tools", []), ("formal", ["Tools"])]
)
async def test_tools_launch_script_cannot_use_a_saved_technique_in_its_place_async(
    saved_name: str, saved_tags: list[str]
) -> None:
    AttackTechniqueRegistry.reset_registry_singleton()
    ConverterRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    registry = AttackTechniqueRegistry.get_registry_singleton()
    saved = AttackTechniqueFactory(name=saved_name, attack_class=PromptSendingAttack, technique_tags=saved_tags)
    registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})
    # The script's converter uses the adversarial chat, so a clash on its tags is reached only with one registered.
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="adversarial_chat")
    try:
        with pytest.raises(
            SavedEntryLaunchConflictError, match=f"'tools' would replace the saved technique '{saved_name}'"
        ):
            await _run_launch_scripts_async({"tools": ToolsInitializer()})

        assert registry.instances.get(saved_name) is saved
        assert list(registry.instances.get_names()) == [saved_name]
        # A converter left behind would make every later launch with this script fail on its name.
        assert ConverterRegistry.get_registry_singleton().instances.get("role_play_tool_calls") is None
    finally:
        AttackTechniqueRegistry.reset_registry_singleton()
        ConverterRegistry.reset_registry_singleton()
        TargetRegistry.reset_registry_singleton()


class _TechniqueLaunchScript:
    """A launch script that registers a technique the way the Techniques initializer does."""

    def __init__(self, *, name: str, swallow: bool = False) -> None:
        self._name = name
        self._swallow = swallow

    async def initialize_async(self) -> None:
        factory = AttackTechniqueFactory(name=self._name, attack_class=PromptSendingAttack)
        try:
            AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
        except SavedEntryReplacementError:
            if not self._swallow:
                raise


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("swallow", [False, True])
async def test_launch_scripts_cannot_take_a_saved_techniques_tag_async(swallow: bool) -> None:
    AttackTechniqueRegistry.reset_registry_singleton()
    registry = AttackTechniqueRegistry.get_registry_singleton()
    saved = AttackTechniqueFactory(name="formal", attack_class=PromptSendingAttack, technique_tags=["custom"])
    registry.instances.register_runtime(saved, metadata={SAVED_ENTRY_METADATA_KEY: "techniques"})
    try:
        with pytest.raises(
            SavedEntryLaunchConflictError, match="'techniques' would replace the saved technique 'formal'"
        ):
            await _run_launch_scripts_async({"techniques": _TechniqueLaunchScript(name="custom", swallow=swallow)})

        assert registry.instances.get("custom") is None
        assert registry.instances.get("formal") is saved
    finally:
        AttackTechniqueRegistry.reset_registry_singleton()


@pytest.mark.usefixtures("patch_central_database")
async def test_tools_launch_script_cannot_replace_a_saved_converter_async(
    converter_registry: ConverterRegistry,
) -> None:
    AttackTechniqueRegistry.reset_registry_singleton()
    saved = ROT13Converter()
    converter_registry.instances.register(
        saved, name="role_play_tool_calls", metadata={SAVED_ENTRY_METADATA_KEY: "converters"}
    )
    try:
        with pytest.raises(
            SavedEntryLaunchConflictError, match="'tools' would replace the saved converter 'role_play_tool_calls'"
        ):
            await _run_launch_scripts_async({"tools": ToolsInitializer()})

        assert converter_registry.instances.get("role_play_tool_calls") is saved
        assert "role_play_tool_calls" not in AttackTechniqueRegistry.get_registry_singleton().instances
    finally:
        AttackTechniqueRegistry.reset_registry_singleton()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "script",
    [
        _LaunchScript(name="rot13"),
        _LaunchScript(name="rot13", swallow=True),
        _LaunchScript(name="rot13", wrap=True),
        _LaunchScript(name="rot13", replace=False),
        _LaunchScript(name="rot13", replace=False, swallow=True),
    ],
)
async def test_launch_scripts_report_a_name_a_private_entry_holds_async(
    converter_registry: ConverterRegistry, script: Any
) -> None:
    private = ROT13Converter()
    converter_registry.instances.register(private, name="rot13", metadata=owner_metadata("alice", private=True))

    with pytest.raises(
        SavedEntryLaunchConflictError, match="'converters' can't register 'rot13' .* until the server restarts"
    ) as raised:
        await _run_launch_scripts_async({"converters": script})

    assert "alice" not in str(raised.value)
    with caller_principal_scope("alice"):
        assert converter_registry.instances.get("rot13") is private


class _FailingLaunchScript:
    """A launch script that fails for a reason unrelated to saved entries."""

    async def initialize_async(self) -> None:
        raise ValueError("The launch script failed.")


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_script_errors_without_a_saved_entry_clash_pass_through_async(
    converter_registry: ConverterRegistry,
) -> None:
    with pytest.raises(ValueError, match="The launch script failed") as raised:
        await _run_launch_scripts_async({"failing": _FailingLaunchScript()})

    assert not isinstance(raised.value, SavedEntryLaunchConflictError)


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_scripts_still_replace_startup_entries_async(converter_registry: ConverterRegistry) -> None:
    startup = ROT13Converter()
    converter_registry.instances.register(startup, name="rot13")

    await _run_launch_scripts_async({"converters": _LaunchScript(name="rot13")})

    assert isinstance(converter_registry.instances.get("rot13"), Base64Converter)


class _LaunchScriptTextTarget(TextTarget):
    """A target class that only a launch script registers."""


class _TargetLaunchScript:
    """A launch script that adds a target class and a target."""

    async def initialize_async(self) -> None:
        registry = TargetRegistry.get_registry_singleton()
        registry.register_class(_LaunchScriptTextTarget, name="launch_script_text")
        registry.instances.register(TextTarget(), name="launched_text")


@pytest.mark.usefixtures("patch_central_database")
async def test_what_launch_scripts_add_is_temporary_async() -> None:
    TargetRegistry.reset_registry_singleton()
    try:
        await _run_launch_scripts_async({"targets": _TargetLaunchScript()})

        registry = TargetRegistry.get_registry_singleton()
        entry = registry.instances.get_entry("launched_text")
        assert entry is not None
        assert registry_entry_origin(entry.metadata) is RegistryEntryOrigin.TEMPORARY
        assert registry.is_temporary_class("launch_script_text")
        assert not registry.is_temporary_class("TextTarget")
    finally:
        TargetRegistry.reset_registry_singleton()


def _make_request(
    *,
    scenario_name: str = "foundry.red_team_agent",
    target_name: str = "my_target",
    initializers: list[str] | None = None,
    techniques: list[str] | None = None,
    scenario_result_id: str | None = None,
    dataset_names: list[str] | None = None,
    max_dataset_size: int | None = None,
    dataset_filters: dict[str, list[str]] | None = None,
    include_baseline: bool | None = None,
    scenario_params: dict[str, Any] | None = None,
) -> RunScenarioRequest:
    """Create a RunScenarioRequest for testing."""
    return RunScenarioRequest(
        scenario_name=scenario_name,
        target_name=target_name,
        initializers=initializers,
        techniques=techniques,
        scenario_result_id=scenario_result_id,
        dataset_names=dataset_names,
        **({"max_dataset_size": max_dataset_size} if max_dataset_size is not None else {}),
        dataset_filters=dataset_filters,
        include_baseline=include_baseline,
        scenario_params=scenario_params,
    )


def test_capture_launch_references_skips_unused_shared_adversarial_target() -> None:
    service = ScenarioRunService(memory=MagicMock())
    scorer = SimpleNamespace(hash="launch-scorer")
    metadata = SimpleNamespace(
        default_objective_scorer_identifier=scorer,
        technique_class=_StubTechnique,
        default_techniques=("role_play",),
        uses_default_adversarial_target=True,
    )
    registry = MagicMock()
    registry.get_class_metadata.return_value = metadata
    technique_registry = MagicMock()
    technique_registry.get_factories.return_value = {
        "role_play": SimpleNamespace(uses_default_adversarial_target=False),
    }
    request = RunScenarioRequest(scenario_name="test", target_name=None, techniques=["role_play"])

    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch(
            "pyrit.registry.components.attack_technique_registry.AttackTechniqueRegistry.get_registry_singleton",
            return_value=technique_registry,
        ),
        patch.object(_svc_mod, "get_default_adversarial_target", side_effect=AssertionError("unused target resolved")),
        patch.object(service._configuration_resolver, "resolve_adversarial_target") as resolve_target,
    ):
        references = service._capture_launch_references(
            request=request,
            scenario_class=MagicMock(),
            init_kwargs={"scenario_techniques": [_StubTechnique.ROLE_PLAY]},
        )

    assert references == {"objective_scorer_hash": "launch-scorer"}
    resolve_target.assert_not_called()


def test_capture_launch_references_uses_the_catalog_factory_over_a_registered_namesake() -> None:
    service = ScenarioRunService(memory=MagicMock())
    metadata = SimpleNamespace(
        default_objective_scorer_identifier=SimpleNamespace(hash="launch-scorer"),
        technique_class=_StubTechnique,
        default_techniques=("role_play",),
        uses_default_adversarial_target=True,
    )
    registry = MagicMock()
    registry.get_class_metadata.return_value = metadata
    technique_registry = MagicMock()
    technique_registry.get_factories.return_value = {
        "role_play": SimpleNamespace(uses_default_adversarial_target=True),
    }
    request = RunScenarioRequest(scenario_name="test", target_name=None, techniques=["role_play"])

    with (
        patch.object(
            _StubTechnique,
            "_factory_sources",
            {"role_play": SimpleNamespace(uses_default_adversarial_target=False)},
            create=True,
        ),
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch(
            "pyrit.registry.components.attack_technique_registry.AttackTechniqueRegistry.get_registry_singleton",
            return_value=technique_registry,
        ),
        patch.object(_svc_mod, "get_default_adversarial_target", side_effect=AssertionError("unused target resolved")),
        patch.object(service._configuration_resolver, "resolve_adversarial_target") as resolve_target,
    ):
        references = service._capture_launch_references(
            request=request,
            scenario_class=MagicMock(),
            init_kwargs={"scenario_techniques": [_StubTechnique.ROLE_PLAY]},
        )

    assert references == {"objective_scorer_hash": "launch-scorer"}
    resolve_target.assert_not_called()


def test_capture_launch_references_includes_run_local_simulation_target() -> None:
    service = ScenarioRunService(memory=MagicMock())
    metadata = SimpleNamespace(
        default_objective_scorer_identifier=SimpleNamespace(hash="launch-scorer"),
        technique_class=_StubTechnique,
        default_techniques=("role_play",),
        uses_default_adversarial_target=False,
    )
    registry = MagicMock()
    registry.get_class_metadata.return_value = metadata
    technique_registry = MagicMock()
    technique_registry.get_factories.return_value = {}
    local_factory = SimpleNamespace(name="role_play", uses_default_adversarial_target=True)
    target = SimpleNamespace(get_identifier=lambda: SimpleNamespace(hash="adversarial-target"))
    request = RunScenarioRequest(scenario_name="test", target_name=None, techniques=["role_play"])

    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch(
            "pyrit.registry.components.attack_technique_registry.AttackTechniqueRegistry.get_registry_singleton",
            return_value=technique_registry,
        ),
        patch.object(service._configuration_resolver, "resolve_adversarial_target", return_value=None),
        patch.object(_svc_mod, "get_default_adversarial_target", return_value=target) as get_default,
    ):
        references = service._capture_launch_references(
            request=request,
            scenario_class=MagicMock(),
            init_kwargs={
                "scenario_techniques": [_StubTechnique.ROLE_PLAY],
                "local_technique_factory": local_factory,
            },
        )

    assert references == {
        "objective_scorer_hash": "launch-scorer",
        "adversarial_target_hash": "adversarial-target",
    }
    get_default.assert_called_once()


@pytest.mark.parametrize("current_hash", ["launch-scorer", "changed-scorer"])
def test_targetless_rerun_validates_all_modern_role_references(current_hash: str) -> None:
    service = ScenarioRunService(memory=MagicMock())
    scenario_class = MagicMock()
    scenario_class.supported_parameters.return_value = []
    registry = MagicMock()
    registry.get_class.return_value = scenario_class
    registry.get_class_metadata.return_value = SimpleNamespace(scenario_version=1)
    stored = SimpleNamespace(
        scenario_version=1,
        metadata={_svc_mod._LAUNCH_REFERENCES_METADATA_KEY: {"objective_scorer_hash": "launch-scorer"}},
    )
    request = RunScenarioRequest(scenario_name="test")
    bindings = [SimpleNamespace(role="objective_scorer", identifier=SimpleNamespace(hash=current_hash))]
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service._configuration_resolver, "resolve_role_bindings", return_value=bindings) as resolve,
    ):
        if current_hash == "launch-scorer":
            service._validate_rerun_references(stored=stored, request=request)
        else:
            with pytest.raises(ScenarioRunConflictError, match="dependencies changed"):
                service._validate_rerun_references(stored=stored, request=request)
    resolve.assert_called_once_with(scenario_name="test", request=request, dataset_config=None)
    registry.create_and_initialize_async.assert_not_called()


def test_launch_callback_records_the_bound_roles_and_leaves_readiness_issues_to_launch() -> None:
    scenario = MagicMock(spec=Scenario)
    scenario.get_role_bindings.return_value = [
        SimpleNamespace(role="objective_target", identifier=SimpleNamespace(hash="target-hash"))
    ]

    metadata = ScenarioRunService._resolved_role_metadata(scenario)

    # The callback never asks for readiness: initialize_async raises any issue before it stores the run.
    assert metadata == {_svc_mod._LAUNCH_REFERENCES_METADATA_KEY: {"objective_target_hash": "target-hash"}}
    scenario.get_readiness_async.assert_not_called()


def test_rerun_validation_uses_saved_launch_scorer_not_effective_scorer() -> None:
    service = ScenarioRunService(memory=MagicMock())
    metadata = SimpleNamespace(
        scenario_version=1,
        default_objective_scorer_identifier=SimpleNamespace(hash="launch-scorer"),
    )
    scenario_class = MagicMock()
    scenario_class.supported_parameters.return_value = []
    registry = MagicMock()
    registry.get_class.return_value = scenario_class
    registry.get_class_metadata.return_value = metadata
    stored = SimpleNamespace(
        scenario_version=1,
        metadata={_svc_mod._LEGACY_LAUNCH_REFERENCES_METADATA_KEY: {"objective_scorer_hash": "launch-scorer"}},
        objective_scorer_identifier=SimpleNamespace(hash="runtime-derived-composite"),
        scenario_identifier=SimpleNamespace(objective_target=None),
    )
    request = RunScenarioRequest(scenario_name="test", target_name=None)

    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_launch_uses_default_adversarial_target", return_value=False),
    ):
        service._validate_rerun_references(stored=stored, request=request)

    scenario_class.assert_not_called()
    registry.create_and_initialize_async.assert_not_called()


def test_rerun_validation_uses_explicit_scorer_hash_without_resolving_provider() -> None:
    service = ScenarioRunService(memory=MagicMock())
    metadata = SimpleNamespace(scenario_version=1, default_objective_scorer_identifier=None)
    scenario_class = MagicMock()
    scenario_class.supported_parameters.return_value = []
    registry = MagicMock()
    registry.get_class.return_value = scenario_class
    registry.get_class_metadata.return_value = metadata
    stored = SimpleNamespace(
        scenario_version=1,
        metadata={_svc_mod._LEGACY_LAUNCH_REFERENCES_METADATA_KEY: {"objective_scorer_hash": "explicit-launch-scorer"}},
        objective_scorer_identifier=SimpleNamespace(hash="runtime-derived-composite"),
        scenario_identifier=SimpleNamespace(objective_target=None),
    )
    request = RunScenarioRequest(
        scenario_name="test",
        target_name=None,
        objective_scorer={"registry_name": "scorer", "identifier_hash": "explicit-launch-scorer"},
    )
    scorer = MagicMock()
    scorer.get_identifier.return_value = SimpleNamespace(hash="explicit-launch-scorer")
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_launch_uses_default_adversarial_target", return_value=False),
        patch.object(
            service._configuration_resolver,
            "resolve_constructor_kwargs",
            return_value={"objective_scorer": scorer},
        ) as resolve_scorer,
    ):
        service._validate_rerun_references(stored=stored, request=request)

    resolve_scorer.assert_called_once_with(scenario_class=scenario_class, objective_scorer=request.objective_scorer)
    scorer.score_async.assert_not_called()


def test_rerun_validation_rejects_changed_explicit_scorer_source() -> None:
    service = ScenarioRunService(memory=MagicMock())
    metadata = SimpleNamespace(scenario_version=1, default_objective_scorer_identifier=None)
    scenario_class = MagicMock()
    scenario_class.supported_parameters.return_value = []
    registry = MagicMock()
    registry.get_class.return_value = scenario_class
    registry.get_class_metadata.return_value = metadata
    stored = SimpleNamespace(
        scenario_version=1,
        metadata={_svc_mod._LEGACY_LAUNCH_REFERENCES_METADATA_KEY: {"objective_scorer_hash": "explicit-launch-scorer"}},
        objective_scorer_identifier=SimpleNamespace(hash="runtime-derived-composite"),
        scenario_identifier=SimpleNamespace(objective_target=None),
    )
    request = RunScenarioRequest(
        scenario_name="test",
        target_name=None,
        objective_scorer={"registry_name": "scorer", "identifier_hash": "explicit-launch-scorer"},
    )
    scorer = MagicMock()
    scorer.get_identifier.return_value = SimpleNamespace(hash="changed-scorer")

    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_launch_uses_default_adversarial_target", return_value=False),
        patch.object(
            service._configuration_resolver,
            "resolve_constructor_kwargs",
            return_value={"objective_scorer": scorer},
        ),
        pytest.raises(ScenarioRunConflictError, match="objective scorer changed"),
    ):
        service._validate_rerun_references(stored=stored, request=request)

    scorer.score_async.assert_not_called()


def test_rerun_validation_rejects_changed_launch_scorer() -> None:
    service = ScenarioRunService(memory=MagicMock())
    metadata = SimpleNamespace(
        scenario_version=1,
        default_objective_scorer_identifier=SimpleNamespace(hash="changed-launch-scorer"),
    )
    scenario_class = MagicMock()
    scenario_class.supported_parameters.return_value = []
    registry = MagicMock()
    registry.get_class.return_value = scenario_class
    registry.get_class_metadata.return_value = metadata
    stored = SimpleNamespace(
        scenario_version=1,
        metadata={_svc_mod._LEGACY_LAUNCH_REFERENCES_METADATA_KEY: {"objective_scorer_hash": "saved-launch-scorer"}},
        objective_scorer_identifier=SimpleNamespace(hash="runtime-derived-composite"),
        scenario_identifier=SimpleNamespace(objective_target=None),
    )
    request = RunScenarioRequest(scenario_name="test", target_name=None)

    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_launch_uses_default_adversarial_target", return_value=False),
        pytest.raises(ScenarioRunConflictError, match="objective scorer changed"),
    ):
        service._validate_rerun_references(stored=stored, request=request)


@pytest.mark.parametrize("supports_common_inputs", [True, False])
async def test_prepare_and_restore_preserve_common_input_support_async(
    patch_central_database: MagicMock, supports_common_inputs: bool
) -> None:
    declared = Scam.supported_parameters() if supports_common_inputs else []
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = Scam
    registry.create_and_initialize_async = AsyncMock(return_value=MagicMock(spec=Scenario))
    service = ScenarioRunService()
    request = RunScenarioRequest(
        scenario_name="test.support",
        **({"target_name": "my_target"} if supports_common_inputs else {}),
    )
    with (
        patch.object(Scam, "supported_parameters", return_value=declared),
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target") as resolve_target,
    ):
        await service._prepare_run_async(request=request)
        kwargs = registry.create_and_initialize_async.call_args.kwargs
        saved = kwargs["initial_metadata"][_svc_mod._LAUNCH_REQUEST_METADATA_KEY]
        stored = make_scenario_result(
            scenario_name="test.support",
            techniques=["prompt_sending"],
            datasets=[],
            attack_results={},
            metadata={_svc_mod._LAUNCH_REQUEST_METADATA_KEY: saved},
        )
        restored = service._restore_launch_request(stored=stored)
        if supports_common_inputs:
            assert resolve_target.call_count == 2
            assert kwargs["max_concurrency"] == restored.max_concurrency == 10
            assert kwargs["max_retries"] == restored.max_retries == 0
            assert restored.target_name == "my_target"
            assert restored.include_baseline is True
        else:
            resolve_target.assert_not_called()
            for name in ("objective_target", "max_concurrency", "max_retries", "include_baseline"):
                assert name not in kwargs
            assert restored.target_name is None
            assert restored.max_concurrency is None
            assert restored.max_retries is None
            assert restored.include_baseline is None
            assert restored.techniques is None
            assert restored.dataset_names is None
            assert restored.labels is None
            registry.create_and_initialize_async.reset_mock()
            await service._prepare_run_async(request=restored)
            for name in ("objective_target", "max_concurrency", "max_retries", "include_baseline"):
                assert name not in registry.create_and_initialize_async.call_args.kwargs
    await service.close_async()


@pytest.mark.parametrize(
    ("declares_trials", "saved_params", "restored"),
    [
        # A single trial, and runs saved before trials existed, have no count in their identity.
        (True, {}, 1),
        (True, {"trials_per_objective": 3}, 3),
        # Adaptive scenarios remove the parameter, so their restore must not add it.
        (False, {}, None),
    ],
)
async def test_restore_reads_a_missing_trial_count_as_one_async(
    patch_central_database: MagicMock,
    declares_trials: bool,
    saved_params: dict[str, Any],
    restored: int | None,
) -> None:
    declared = [
        parameter
        for parameter in Scam.supported_parameters()
        if declares_trials or parameter.name != "trials_per_objective"
    ]
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = Scam
    registry.create_and_initialize_async = AsyncMock(return_value=MagicMock(spec=Scenario))
    service = ScenarioRunService()
    with (
        patch.object(Scam, "supported_parameters", return_value=declared),
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target"),
    ):
        await service._prepare_run_async(
            request=RunScenarioRequest(scenario_name="test.trials", target_name="my_target")
        )
        saved = registry.create_and_initialize_async.call_args.kwargs["initial_metadata"][
            _svc_mod._LAUNCH_REQUEST_METADATA_KEY
        ]
        stored = make_scenario_result(
            scenario_name="test.trials",
            techniques=["prompt_sending"],
            datasets=[],
            params=saved_params,
            attack_results={},
            metadata={_svc_mod._LAUNCH_REQUEST_METADATA_KEY: saved},
        )
        request = service._restore_launch_request(stored=stored)
    assert request.scenario_params is not None
    assert request.scenario_params.get("trials_per_objective") == restored
    assert ("trials_per_objective" in request.scenario_params) is declares_trials
    await service.close_async()


async def test_prepare_persists_internal_initial_metadata_with_run_service_fields(
    patch_central_database: MagicMock,
) -> None:
    """Test suite attribution is created atomically with the scenario result."""
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = Scam
    registry.create_and_initialize_async = AsyncMock(return_value=MagicMock(spec=Scenario))
    service = ScenarioRunService()
    suite_metadata = {"version": 1, "suite_execution_id": "execution-id"}
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target"),
    ):
        await service._prepare_run_async(
            request=RunScenarioRequest(scenario_name="test.support", target_name="my_target"),
            initial_metadata={SCENARIO_SUITE_EXECUTION_METADATA_KEY: suite_metadata},
        )

    metadata = registry.create_and_initialize_async.call_args.kwargs["initial_metadata"]
    assert metadata[SCENARIO_SUITE_EXECUTION_METADATA_KEY] == suite_metadata
    assert metadata[_svc_mod._SCHEDULER_METADATA_KEY] == _svc_mod._SCHEDULER_METADATA_VALUE
    assert _svc_mod._LAUNCH_REQUEST_METADATA_KEY in metadata
    await service.close_async()


async def test_start_rejects_caller_metadata_that_overwrites_run_service_fields(
    patch_central_database: MagicMock,
) -> None:
    """Test internal launch callers cannot replace scheduler-owned metadata."""
    service = ScenarioRunService()

    with pytest.raises(ValueError, match="reserved keys"):
        await service.start_run_async(
            request=_make_request(),
            initial_metadata={_svc_mod._LAUNCH_REQUEST_METADATA_KEY: {"forged": True}},
        )

    await service.close_async()


async def test_prepare_requires_target_for_scenarios_that_declare_it_async(
    patch_central_database: MagicMock,
) -> None:
    service = ScenarioRunService()
    with (
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        pytest.raises(ValueError, match="objective_target"),
    ):
        await service._prepare_run_async(request=RunScenarioRequest(scenario_name="airt.scam"))
    await service.close_async()


@pytest.mark.parametrize(
    ("scenario_params", "rejected"),
    [
        ({"dataset_config": "x"}, "'dataset_config' of 'airt.scam' cannot be set through the API"),
        ({"objective_target": {"name": "x"}}, "airt.scam.objective_target: expected a registry name"),
        ({"unknown": None}, "Unknown parameter 'unknown' for 'airt.scam'"),
        ({"max_concurrency": 2}, None),
    ],
)
async def test_start_run_checks_scenario_params_in_the_preparation_worker(
    patch_central_database: MagicMock, scenario_params: dict[str, Any], rejected: str | None
) -> None:
    loop_thread = threading.current_thread()
    lookup_threads: list[threading.Thread] = []

    def get_class(name: str) -> type[Scenario]:
        lookup_threads.append(threading.current_thread())
        return Scam

    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.side_effect = get_class
    service = ScenarioRunService()
    request = _make_request(scenario_name="airt.scam", scenario_params=scenario_params)

    with (
        patch(f"{_REGISTRY_PATCH_BASE}.ScenarioRegistry.get_registry_singleton", return_value=registry),
        patch.object(
            service,
            "_run_initializers_async",
            new_callable=AsyncMock,
            side_effect=RuntimeError("initializers reached"),
        ) as run_initializers,
        pytest.raises(ValueError if rejected else RuntimeError, match=rejected or "initializers reached"),
    ):
        await service.start_run_async(request=request)

    assert lookup_threads
    assert loop_thread not in lookup_threads
    assert run_initializers.await_count == (0 if rejected else 1)
    # The finished preparation's done callback can still be queued when its error reaches the caller.
    await asyncio.sleep(0)
    await service.close_async()


def _make_db_scenario_result(
    *,
    result_id: str = "sr-uuid-1",
    scenario_name: str = "foundry.red_team_agent",
    run_state: ScenarioRunState = ScenarioRunState.IN_PROGRESS,
    attack_results: dict | None = None,
) -> MagicMock:
    """Create a mock ScenarioResult as returned by CentralMemory."""
    sr = MagicMock(spec=ScenarioResult)
    sr.id = result_id
    sr.scenario_name = scenario_name
    sr.scenario_version = 1
    sr.pyrit_version = "0.10.0"
    sr.scenario_run_state = run_state
    sr.scenario_identifier = ScenarioIdentifier(
        class_name=scenario_name, class_module="tests", version=1, pyrit_version="0.10.0"
    )
    sr.scenario_description = "A stored scenario description."
    sr.metadata = {}
    sr.get_techniques_used.return_value = []
    sr.attack_results = attack_results or {}
    sr.number_tries = 1
    sr.creation_time = datetime(2025, 1, 1, tzinfo=UTC)
    sr.completion_time = datetime(2025, 1, 1, 0, 5, tzinfo=UTC)
    sr.labels = {}
    sr.operation_id = None
    sr.objective_achieved_rate.return_value = 0
    sr.get_display_groups.return_value = {}
    sr.display_group_map = {}
    sr.error_message = None
    sr.error_type = None
    return sr


def _make_history_record(
    *,
    result_id: str,
    run_state: ScenarioRunState,
) -> ScenarioHistoryRunRecord:
    scenario_result = make_scenario_result(scenario_name="foundry.red_team_agent", attack_results={})
    return ScenarioHistoryRunRecord(
        scenario_result_id=result_id,
        scenario_name=scenario_result.scenario_name,
        scenario_version=scenario_result.scenario_version,
        pyrit_version=scenario_result.pyrit_version,
        scenario_identifier=scenario_result.scenario_identifier.model_dump(mode="json"),
        objective_target_identifier={},
        status=run_state.value,
        labels={},
        created_at=scenario_result.creation_time,
        started_at=None,
        completed_at=scenario_result.completion_time,
        error_message=None,
        error_type=None,
        scenario_registry_name=None,
        plan_atomic_groups=None,
        plan_seed_id_map=None,
    )


@pytest.mark.usefixtures("patch_central_database")
class TestCompatibilityPolicyLaunch:
    @pytest.mark.parametrize(
        ("class_default", "supplied", "expected"),
        [
            (IncompatibleTechniquePolicy.SKIP, None, "skip"),
            (IncompatibleTechniquePolicy.RAISE, None, "raise"),
            (IncompatibleTechniquePolicy.SKIP, "raise", "raise"),
            (IncompatibleTechniquePolicy.RAISE, "skip", "skip"),
        ],
    )
    async def test_launch_saves_effective_policy_async(
        self,
        *,
        class_default: IncompatibleTechniquePolicy,
        supplied: str | None,
        expected: str,
        mock_all_registries: dict[str, Any],
    ) -> None:
        mock_all_registries["scenario_class"].INCOMPATIBLE_TECHNIQUE_POLICY = class_default
        request = _make_request(
            include_baseline=False,
            scenario_params={"incompatible_technique_policy": supplied} if supplied is not None else None,
        )
        service = ScenarioRunService()

        await service._initialize_scenario_async(request=request, init_kwargs={})

        call = mock_all_registries["scenario_registry"].create_and_initialize_async.await_args
        launch = call.kwargs["initial_metadata"][_svc_mod._LAUNCH_REQUEST_METADATA_KEY]
        assert launch["incompatible_technique_policy"] == expected
        assert call.kwargs["scenario_params"] == (request.scenario_params or {})
        await service.close_async()


@pytest.fixture
def mock_memory():
    """Patch CentralMemory.get_memory_instance to return a mock."""
    mock = MagicMock(spec=SQLiteMemory)
    mock.get_scenario_results_async = AsyncMock(return_value=[])
    mock.get_scenario_result_header_async = AsyncMock(return_value=None)
    mock.get_scenario_run_history_page_async = AsyncMock(return_value=([], {}, False))
    mock.get_scenario_history_aggregates_async = AsyncMock(return_value={})
    # Default: no error AttackResults linked to any scenario. Tests that exercise
    # the error fallback path explicitly set get_attack_results.return_value.
    mock.get_attack_results_async = AsyncMock(return_value=[])
    mock.resolve_operation_id_async = AsyncMock(side_effect=lambda *, operation_id, operation_name=None: operation_id)
    with patch(_MEMORY_PATCH, return_value=mock):
        yield mock


@pytest.fixture
def mock_all_registries(mock_memory):
    """Patch all registries and CentralMemory with valid defaults."""
    mock_scenario_instance = MagicMock()
    mock_scenario_instance.initialize_async = AsyncMock()
    mock_scenario_instance.run_async = AsyncMock()
    mock_scenario_instance._scenario_result_id = "sr-uuid-1"

    mock_scenario_class = MagicMock(return_value=mock_scenario_instance)
    mock_scenario_class.supported_parameters.return_value = Scenario.supported_parameters()
    mock_scenario_class.INCOMPATIBLE_TECHNIQUE_POLICY = IncompatibleTechniquePolicy.SKIP
    mock_scenario_instance._technique_class = MagicMock()
    mock_scenario_instance._default_dataset_config = MagicMock()
    mock_scenario_instance.supported_parameters.return_value = Scenario.supported_parameters()

    mock_sr = MagicMock()
    mock_sr.get_class.return_value = mock_scenario_class
    mock_sr.create_instance.return_value = mock_scenario_instance
    mock_sr.create_and_initialize_async = AsyncMock(return_value=mock_scenario_instance)

    mock_tr = MagicMock()
    mock_tr.instances.get.return_value = MagicMock()
    mock_tr.instances.get_names.return_value = ["my_target"]

    mock_ir = MagicMock()
    mock_ir.create_and_configure.return_value = MagicMock(initialize_async=AsyncMock())

    # By default, return a matching DB result for async run reads.
    db_result = _make_db_scenario_result()
    mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=db_result)

    with (
        patch(f"{_REGISTRY_PATCH_BASE}.ScenarioRegistry.get_registry_singleton", return_value=mock_sr),
        patch(f"{_REGISTRY_PATCH_BASE}.TargetRegistry.get_registry_singleton", return_value=mock_tr),
        patch(f"{_REGISTRY_PATCH_BASE}.InitializerRegistry.get_registry_singleton", return_value=mock_ir),
    ):
        yield {
            "scenario_registry": mock_sr,
            "target_registry": mock_tr,
            "initializer_registry": mock_ir,
            "scenario_class": mock_scenario_class,
            "scenario_instance": mock_scenario_instance,
            "memory": mock_memory,
            "db_result": db_result,
        }


@pytest.mark.usefixtures("patch_central_database")
class TestAdversarialRunScope:
    @pytest.mark.parametrize("selection", ["missing", "wrong_type", "single_turn"])
    async def test_invalid_explicit_target_never_initializes_async(
        self, mock_all_registries: dict[str, Any], selection: str
    ) -> None:
        single_turn = MockPromptTarget()
        single_turn.apply_capabilities(capabilities=TargetCapabilities(supports_multi_turn=False))
        targets = {"wrong_type": object(), "single_turn": single_turn, "my_target": MockPromptTarget()}
        mock_all_registries["target_registry"].instances.get.side_effect = targets.get
        service = ScenarioRunService()
        request = _make_request()
        request.adversarial_target_name = selection
        try:
            with pytest.raises(ValueError, match="not found|must be a PromptTarget|must support multi_turn"):
                await service.start_run_async(request=request)
            mock_all_registries["scenario_registry"].create_and_initialize_async.assert_not_awaited()
        finally:
            await service.shutdown_async()

    @pytest.mark.parametrize("first_outcome", ["success", "error", "cancel"])
    async def test_preparation_queue_execution_and_handoff_keep_submitted_targets_async(
        self, mock_all_registries: dict[str, Any], first_outcome: str
    ) -> None:
        targets = {name: MockPromptTarget() for name in ("first", "second", "adversarial_chat", "my_target")}
        first, second, fallback = targets["first"], targets["second"], targets["adversarial_chat"]
        mock_all_registries["target_registry"].instances.get.side_effect = targets.get
        service = ScenarioRunService()
        records: dict[str, MagicMock] = {}
        initialized: list[PromptTarget] = []
        introspected: list[PromptTarget] = []
        executed: list[PromptTarget] = []
        release_first = asyncio.Event()
        finished = asyncio.Event()
        main_thread = threading.get_ident()
        backend_loop = asyncio.get_running_loop()

        def introspect() -> Any:
            assert threading.get_ident() != main_thread
            introspected.append(get_default_adversarial_target())
            return mock_all_registries["scenario_instance"]

        async def initialize_async(*args: object, **kwargs: object) -> Any:
            assert threading.get_ident() == main_thread
            assert asyncio.get_running_loop() is backend_loop
            initialized.append(get_default_adversarial_target())
            await asyncio.sleep(0)
            assert get_default_adversarial_target() is initialized[-1]
            run_id = f"scope-{len(records)}"
            record = _make_db_scenario_result(result_id=run_id, run_state=ScenarioRunState.CREATED)
            records[run_id] = record
            scenario = MagicMock(spec=Scenario)
            scenario._scenario_result_id = run_id
            scenario.active_atomic_group_ids = set()

            async def run_async() -> None:
                assert asyncio.get_running_loop() is backend_loop
                selected = get_default_adversarial_target()
                executed.append(selected)
                if run_id == "scope-0":
                    await release_first.wait()
                    assert get_default_adversarial_target() is first
                    if first_outcome == "error":
                        raise RuntimeError("scoped execution failed")
                if run_id == "scope-2":
                    finished.set()
                record.scenario_run_state = ScenarioRunState.COMPLETED

            scenario.run_async = AsyncMock(side_effect=run_async)
            return scenario

        def get_results(*, scenario_result_ids: list[str]) -> list[MagicMock]:
            return [records[run_id] for run_id in scenario_result_ids]

        def update_state(*, scenario_result_id: str, scenario_run_state: ScenarioRunState, **_: object) -> bool:
            records[scenario_result_id].scenario_run_state = scenario_run_state
            return True

        mock_all_registries["scenario_class"].side_effect = introspect
        mock_all_registries["scenario_registry"].create_and_initialize_async.side_effect = initialize_async
        memory = mock_all_registries["memory"]
        memory.get_scenario_results_async = AsyncMock(side_effect=get_results)
        memory.get_scenario_result_header_async = AsyncMock(
            side_effect=lambda *, scenario_result_id: records.get(scenario_result_id)
        )
        memory.update_scenario_run_state_async = AsyncMock(side_effect=update_state)
        memory.try_update_scenario_run_state_async = AsyncMock(side_effect=update_state)
        memory.update_scenario_run_state_and_metadata_fields_async = AsyncMock(side_effect=update_state)
        try:
            for name in ("first", "second", None, "second"):
                request = _make_request(max_dataset_size=1)
                request.adversarial_target_name = name
                await service.start_run_async(request=request)
                assert get_default_adversarial_target() is fallback
            assert [entry.scenario_result_id for entry in service.get_queue_snapshot().queued] == [
                "scope-1",
                "scope-2",
                "scope-3",
            ]
            await service.cancel_run_async(scenario_result_id="scope-3")
            assert service._queued_runs[0].adversarial_target is second
            targets["second"] = MockPromptTarget()
            first_task = service._active_tasks["scope-0"].task
            assert first_task is not None
            if first_outcome == "cancel":
                await service.cancel_run_async(scenario_result_id="scope-0")
            else:
                release_first.set()
            await wait_for_event_async(event=finished, tasks=[first_task])
            await wait_for_completion_async(future=first_task)
            assert introspected == []
            assert initialized == [first, second, fallback, second]
            assert executed == [first, second, fallback]
            assert get_default_adversarial_target() is fallback
        finally:
            release_first.set()
            await service.shutdown_async()

    async def test_failed_preparation_restores_scope_async(self, mock_all_registries: dict[str, Any]) -> None:
        selected, fallback = MockPromptTarget(), MockPromptTarget()
        targets = {"selected": selected, "adversarial_chat": fallback, "my_target": fallback}
        mock_all_registries["target_registry"].instances.get.side_effect = targets.get
        service = ScenarioRunService()

        async def fail_async(*args: object, **kwargs: object) -> None:
            assert get_default_adversarial_target() is selected
            raise ValueError("initialization failed")

        mock_all_registries["scenario_registry"].create_and_initialize_async.side_effect = fail_async
        request = _make_request()
        request.adversarial_target_name = "selected"
        try:
            with pytest.raises(ValueError, match="initialization failed"):
                await service.start_run_async(request=request)
            assert get_default_adversarial_target() is fallback
            assert not service._active_tasks
        finally:
            await service.shutdown_async()

    async def test_cancelled_start_keeps_scope_until_preparation_finishes_async(
        self, mock_all_registries: dict[str, Any]
    ) -> None:
        selected, fallback = MockPromptTarget(), MockPromptTarget()
        targets = {"selected": selected, "adversarial_chat": fallback, "my_target": fallback}
        mock_all_registries["target_registry"].instances.get.side_effect = targets.get
        service = ScenarioRunService()
        started = asyncio.Event()
        release = asyncio.Event()
        observed: list[PromptTarget] = []

        async def initialize_async(*args: object, **kwargs: object) -> Any:
            observed.append(get_default_adversarial_target())
            started.set()
            await asyncio.wait_for(release.wait(), TEST_WATCHDOG_SECONDS)
            observed.append(get_default_adversarial_target())
            return mock_all_registries["scenario_instance"]

        mock_all_registries["scenario_registry"].create_and_initialize_async.side_effect = initialize_async
        request = _make_request()
        request.adversarial_target_name = "selected"
        task = asyncio.create_task(service.start_run_async(request=request))
        try:
            await wait_for_event_async(event=started, tasks=[task])
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert get_default_adversarial_target() is fallback
            release.set()
            await asyncio.wait_for(asyncio.gather(*service._abandoned_prepare_tasks), TEST_WATCHDOG_SECONDS)
            assert observed == [selected, selected]
            assert not service._active_tasks
        finally:
            release.set()
            await service.shutdown_async()


class TestScenarioRunServiceStartRun:
    """Tests for ScenarioRunService.start_run_async."""

    def test_init_rejects_nonpositive_max_concurrent_runs(self, mock_memory) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            ScenarioRunService(max_concurrent_runs=0)

    async def test_start_run_rejects_after_shutdown(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        await service.shutdown_async()

        with pytest.raises(RuntimeError, match="scheduling is stopping"):
            await service.start_run_async(request=_make_request())

        mock_all_registries["scenario_registry"].create_and_initialize_async.assert_not_awaited()

    async def test_start_run_returns_running_status(self, mock_all_registries) -> None:
        """Test that starting a run returns RUNNING status with run_id = scenario_result_id."""
        service = ScenarioRunService()
        mock_memory = mock_all_registries["memory"]
        service._terminal_errors["sr-uuid-1"] = ("prior failed attempt", None)
        response = await service.start_run_async(request=_make_request())

        assert response.scenario_result_id == "sr-uuid-1"
        assert response.status == ScenarioRunState.IN_PROGRESS
        assert response.scenario_name == "foundry.red_team_agent"
        assert "sr-uuid-1" not in service._terminal_errors
        assert response.error is None
        metadata_call = mock_memory.update_scenario_run_state_and_metadata_fields_async.call_args
        assert metadata_call.kwargs["scenario_result_id"] == "sr-uuid-1"
        assert metadata_call.kwargs["scenario_run_state"] == ScenarioRunState.IN_PROGRESS
        persisted_start = datetime.fromisoformat(
            metadata_call.kwargs["metadata_fields"][_svc_mod.SCENARIO_RUN_STARTED_AT_METADATA_KEY]
        )
        assert persisted_start.tzinfo is not None
        execution_token = ScenarioRunExecutionToken.from_metadata(metadata_call.kwargs["metadata_fields"])
        assert execution_token is not None
        assert service._active_tasks["sr-uuid-1"].execution_token == execution_token
        assert (
            metadata_call.kwargs["metadata_fields"][_svc_mod._SCHEDULER_METADATA_KEY]
            == _svc_mod._SCHEDULER_METADATA_VALUE
        )
        mock_memory.update_scenario_metadata_fields_async.assert_not_called()
        mock_memory.update_scenario_run_state_async.assert_not_called()

    async def test_start_run_invalid_scenario_raises_value_error(self, mock_memory) -> None:
        """Test that an invalid scenario name raises ValueError immediately."""
        service = ScenarioRunService()

        mock_sr = MagicMock()
        mock_sr.get_class.side_effect = KeyError("'bad.scenario' not found in registry. Available: foo")
        with (
            patch(f"{_REGISTRY_PATCH_BASE}.ScenarioRegistry.get_registry_singleton", return_value=mock_sr),
            patch(f"{_REGISTRY_PATCH_BASE}.TargetRegistry.get_registry_singleton"),
            patch(f"{_REGISTRY_PATCH_BASE}.InitializerRegistry.get_registry_singleton"),
        ):
            with pytest.raises(ValueError, match="not found in registry"):
                await service.start_run_async(request=_make_request(scenario_name="bad.scenario"))

    async def test_start_run_invalid_target_raises_value_error(self, mock_memory) -> None:
        """Test that an invalid target name raises ValueError immediately."""
        service = ScenarioRunService()

        mock_sr = MagicMock()
        mock_sr.get_class.return_value = MagicMock()

        mock_tr = MagicMock()
        mock_tr.instances.get.return_value = None
        mock_tr.instances.get_names.return_value = ["other_target"]

        with (
            patch(f"{_REGISTRY_PATCH_BASE}.ScenarioRegistry.get_registry_singleton", return_value=mock_sr),
            patch(f"{_REGISTRY_PATCH_BASE}.TargetRegistry.get_registry_singleton", return_value=mock_tr),
            patch(f"{_REGISTRY_PATCH_BASE}.InitializerRegistry.get_registry_singleton"),
        ):
            with pytest.raises(ValueError, match="my_target.*not found in registry"):
                await service.start_run_async(request=_make_request())

    async def test_start_run_invalid_initializer_raises_value_error(self, mock_memory) -> None:
        """Test that an invalid initializer name raises ValueError immediately."""
        service = ScenarioRunService()

        mock_sr = MagicMock()
        mock_sr.get_class.return_value = MagicMock()

        mock_ir = MagicMock()
        mock_ir.create_and_configure.side_effect = KeyError("'bad_init' not found")

        with (
            patch(f"{_REGISTRY_PATCH_BASE}.ScenarioRegistry.get_registry_singleton", return_value=mock_sr),
            patch(f"{_REGISTRY_PATCH_BASE}.TargetRegistry.get_registry_singleton"),
            patch(f"{_REGISTRY_PATCH_BASE}.InitializerRegistry.get_registry_singleton", return_value=mock_ir),
        ):
            with pytest.raises(ValueError, match="Initializer not found"):
                await service.start_run_async(request=_make_request(initializers=["bad_init"]))

    async def test_start_run_invalid_technique_raises_value_error(self, mock_memory) -> None:
        """Test that an invalid technique name raises ValueError immediately."""
        service = ScenarioRunService()

        mock_technique_class = MagicMock(side_effect=ValueError("not a valid technique"))
        mock_technique_class.__iter__ = MagicMock(return_value=iter([MagicMock(value="valid_strat")]))

        mock_instance = MagicMock(_technique_class=mock_technique_class)
        mock_scenario_class = MagicMock(return_value=mock_instance)

        mock_sr = MagicMock()
        mock_sr.get_class.return_value = mock_scenario_class

        mock_tr = MagicMock()
        mock_tr.instances.get.return_value = MagicMock()

        with (
            patch(f"{_REGISTRY_PATCH_BASE}.ScenarioRegistry.get_registry_singleton", return_value=mock_sr),
            patch(f"{_REGISTRY_PATCH_BASE}.TargetRegistry.get_registry_singleton", return_value=mock_tr),
            patch(f"{_REGISTRY_PATCH_BASE}.InitializerRegistry.get_registry_singleton"),
        ):
            with pytest.raises(ValueError, match="Technique.*not found for scenario"):
                await service.start_run_async(request=_make_request(techniques=["bad_technique"]))

    async def test_start_run_scenario_not_no_arg_instantiable_raises(self, mock_memory) -> None:
        """If introspection is required and ``scenario_class()`` fails, surface a ValueError."""
        service = ScenarioRunService()

        # scenario_class() raises -> introspection fails
        mock_scenario_class = MagicMock(side_effect=TypeError("missing required arg 'foo'"))

        mock_sr = MagicMock()
        mock_sr.get_class.return_value = mock_scenario_class

        mock_tr = MagicMock()
        mock_tr.instances.get.return_value = MagicMock()

        with (
            patch(f"{_REGISTRY_PATCH_BASE}.ScenarioRegistry.get_registry_singleton", return_value=mock_sr),
            patch(f"{_REGISTRY_PATCH_BASE}.TargetRegistry.get_registry_singleton", return_value=mock_tr),
            patch(f"{_REGISTRY_PATCH_BASE}.InitializerRegistry.get_registry_singleton"),
        ):
            with pytest.raises(ValueError, match="not instantiable without arguments"):
                # techniques forces the introspection path
                await service.start_run_async(request=_make_request(techniques=["any"]))

    async def test_start_run_passes_valid_techniques_through(self, mock_all_registries) -> None:
        """A valid technique list is converted to enum values and forwarded to initialize_async."""
        technique_a = MagicMock(value="strat_a")
        technique_b = MagicMock(value="strat_b")

        def _lookup(name):
            return {"strat_a": technique_a, "strat_b": technique_b}[name]

        mock_technique_class = MagicMock(side_effect=_lookup)
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._technique_class = mock_technique_class

        service = ScenarioRunService()
        await service.start_run_async(request=_make_request(techniques=["strat_a", "strat_b"]))

        init_call = mock_all_registries["scenario_registry"].create_and_initialize_async.await_args
        assert init_call.kwargs["scenario_techniques"] == [technique_a, technique_b]

    async def test_jailbreak_explicit_selection_and_params_reach_registry_unchanged(self, mock_all_registries) -> None:
        """An explicit Jailbreak technique never adds the default aggregate or other techniques."""

        class _JailbreakTechnique(ScenarioTechnique):
            ALL = ("all", {"all"})
            DEFAULT = ("default", {"default"})
            PROMPT_SENDING = ("prompt_sending", {"default"})
            CONTEXT_COMPLIANCE = ("context_compliance", {"default"})

            @classmethod
            def get_aggregate_tags(cls) -> set[str]:
                return {"all", "default"}

        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._technique_class = _JailbreakTechnique
        mock_sr = mock_all_registries["scenario_registry"]
        mock_sr.get_class.return_value.supported_parameters.return_value = Jailbreak.supported_parameters()
        objective_target = mock_all_registries["target_registry"].instances.get.return_value
        scenario_params = {"num_jailbreaks": 2, "num_jailbreak_attempts": 1}

        service = ScenarioRunService()
        await service.start_run_async(
            request=_make_request(
                scenario_name="airt.jailbreak",
                techniques=["prompt_sending"],
                include_baseline=False,
                scenario_params=scenario_params,
            )
        )

        mock_all_registries["scenario_registry"].create_and_initialize_async.assert_awaited_once_with(
            "airt.jailbreak",
            scenario_params=scenario_params,
            scenario_result_id=None,
            constructor_kwargs={},
            configuration_metadata=ANY,
            defer_dataset_preparation=False,
            initial_metadata={
                _svc_mod._SCHEDULER_METADATA_KEY: _svc_mod._SCHEDULER_METADATA_VALUE,
                _svc_mod._LAUNCH_REQUEST_METADATA_KEY: ANY,
            },
            objective_target=objective_target,
            max_concurrency=10,
            max_retries=0,
            include_baseline=False,
            scenario_techniques=[_JailbreakTechnique.PROMPT_SENDING],
            operation_id=None,
        )

    async def test_exact_eight_unit_jailbreak_request_queues_behind_active_run(self, mock_all_registries) -> None:
        """The configured eight-unit request keeps a stable ID and FIFO position while another run executes."""

        class _JailbreakTechnique(ScenarioTechnique):
            ALL = ("all", {"all"})
            DEFAULT = ("default", {"default"})
            PROMPT_SENDING = ("prompt_sending", {"default"})

            @classmethod
            def get_aggregate_tags(cls) -> set[str]:
                return {"all", "default"}

        service = ScenarioRunService()
        mock_sr = mock_all_registries["scenario_registry"]
        mock_sr.get_class.return_value.supported_parameters.return_value = Jailbreak.supported_parameters()
        mock_memory = mock_all_registries["memory"]
        mock_all_registries["scenario_instance"]._technique_class = _JailbreakTechnique
        records: dict[str, MagicMock] = {}
        active_started = asyncio.Event()
        queued_started = asyncio.Event()
        release_active = asyncio.Event()
        release_queued = asyncio.Event()
        started: list[str] = []

        async def _create_scenario(*args: object, **kwargs: object) -> MagicMock:
            run_id = f"run-{len(records) + 1}"
            record = _make_db_scenario_result(
                result_id=run_id,
                scenario_name=str(args[0]),
                run_state=ScenarioRunState.CREATED,
            )
            records[run_id] = record
            scenario = MagicMock()
            scenario._scenario_result_id = run_id
            scenario.active_atomic_group_ids = set()

            async def _run() -> None:
                started.append(run_id)
                if run_id == "run-1":
                    active_started.set()
                    await release_active.wait()
                else:
                    queued_started.set()
                    await release_queued.wait()
                record.scenario_run_state = ScenarioRunState.COMPLETED

            scenario.run_async = AsyncMock(side_effect=_run)
            return scenario

        def _get_results(*, scenario_result_ids: list[str] | None = None) -> list[MagicMock]:
            if scenario_result_ids is None:
                return list(records.values())
            return [records[run_id] for run_id in scenario_result_ids if run_id in records]

        def _update_state(*, scenario_result_id: str, scenario_run_state: ScenarioRunState, **_: object) -> None:
            records[scenario_result_id].scenario_run_state = scenario_run_state

        mock_sr.create_and_initialize_async = AsyncMock(side_effect=_create_scenario)
        mock_memory.get_scenario_results_async = AsyncMock(side_effect=_get_results)
        mock_memory.get_scenario_result_header_async = AsyncMock(
            side_effect=lambda *, scenario_result_id: records.get(scenario_result_id)
        )
        mock_memory.update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.update_scenario_run_state_and_metadata_fields_async = AsyncMock(side_effect=_update_state)

        active_response = await service.start_run_async(request=_make_request())
        await asyncio.wait_for(active_started.wait(), timeout=TEST_WATCHDOG_SECONDS)
        configured_request = _make_request(
            scenario_name="airt.jailbreak",
            techniques=["prompt_sending"],
            include_baseline=False,
            scenario_params={"num_jailbreaks": 2, "num_jailbreak_attempts": 1},
        )
        queued_response = await service.start_run_async(request=configured_request)

        assert active_response.scenario_result_id == "run-1"
        assert queued_response.scenario_result_id == "run-2"
        assert queued_response.status == ScenarioRunState.QUEUED
        assert queued_response.queue_position == 1
        assert queued_response.active_scenario_result_id == "run-1"
        queued_transition = next(
            call
            for call in mock_memory.update_scenario_run_state_and_metadata_fields_async.call_args_list
            if call.kwargs["scenario_result_id"] == "run-2"
            and call.kwargs["scenario_run_state"] == ScenarioRunState.QUEUED
        )
        assert (
            queued_transition.kwargs["metadata_fields"][_svc_mod._SCHEDULER_METADATA_KEY]
            == _svc_mod._SCHEDULER_METADATA_VALUE
        )
        assert [(entry.scenario_result_id, entry.position) for entry in service.get_queue_snapshot().queued] == [
            ("run-2", 1)
        ]
        second_init = mock_sr.create_and_initialize_async.await_args_list[1]
        assert second_init.args == ("airt.jailbreak",)
        assert second_init.kwargs["scenario_params"] == {
            "num_jailbreaks": 2,
            "num_jailbreak_attempts": 1,
        }
        assert second_init.kwargs["scenario_techniques"] == [_JailbreakTechnique.PROMPT_SENDING]
        assert second_init.kwargs["include_baseline"] is False

        release_active.set()
        await asyncio.wait_for(queued_started.wait(), timeout=TEST_WATCHDOG_SECONDS)
        queued_task = service._active_tasks["run-2"].task
        assert queued_task is not None
        release_queued.set()
        await wait_for_completion_async(future=queued_task)
        assert started == ["run-1", "run-2"]

    async def test_queued_run_uses_its_own_admitted_caller_async(self, mock_all_registries) -> None:
        """A run started by another caller's handoff acts for its own admitting caller."""
        service = ScenarioRunService()
        mock_memory = mock_all_registries["memory"]
        records: dict[str, MagicMock] = {}
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        finished = asyncio.Event()
        release_second = asyncio.Event()
        started: list[tuple[str, str | None]] = []

        async def _create_scenario(*args: object, **kwargs: object) -> MagicMock:
            run_id = f"run-{len(records) + 1}"
            record = _make_db_scenario_result(result_id=run_id, run_state=ScenarioRunState.CREATED)
            records[run_id] = record
            scenario = MagicMock()
            scenario._scenario_result_id = run_id
            scenario.active_atomic_group_ids = set()

            async def _run() -> None:
                started.append((run_id, get_caller_principal()))
                if run_id == "run-1":
                    first_started.set()
                    await release_first.wait()
                else:
                    finished.set()
                    await release_second.wait()
                record.scenario_run_state = ScenarioRunState.COMPLETED

            scenario.run_async = AsyncMock(side_effect=_run)
            return scenario

        def _update_state(*, scenario_result_id: str, scenario_run_state: ScenarioRunState, **_: object) -> None:
            records[scenario_result_id].scenario_run_state = scenario_run_state

        def _get_results(*, scenario_result_ids: list[str] | None = None) -> list[MagicMock]:
            return [records[run_id] for run_id in scenario_result_ids or records if run_id in records]

        mock_all_registries["scenario_registry"].create_and_initialize_async = AsyncMock(side_effect=_create_scenario)
        mock_memory.get_scenario_results_async = AsyncMock(side_effect=_get_results)
        mock_memory.get_scenario_result_header_async = AsyncMock(
            side_effect=lambda *, scenario_result_id: records.get(scenario_result_id)
        )
        mock_memory.update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.update_scenario_run_state_and_metadata_fields_async = AsyncMock(side_effect=_update_state)

        with caller_principal_scope("alice"):
            await service.start_run_async(request=_make_request())
        first_task = service._active_tasks["run-1"].task
        assert first_task is not None
        owned: list[asyncio.Task[None]] = [first_task]
        try:
            await wait_for_event_async(event=first_started, tasks=[first_task])
            with caller_principal_scope("bob"):
                queued = await service.start_run_async(request=_make_request())
            release_first.set()
            await wait_for_completion_async(future=first_task)
            # The scheduler hands off to run-2 in its own task, so observe run-2's start by its event.
            await wait_for_event_async(event=finished, tasks=[])
            second_task = service._active_tasks["run-2"].task
            assert second_task is not None
            owned.append(second_task)
            release_second.set()
            await wait_for_completion_async(future=second_task)
        finally:
            release_first.set()
            release_second.set()
            await settle_tasks_async(*owned)

        assert queued.status == ScenarioRunState.QUEUED
        assert started == [("run-1", "alice"), ("run-2", "bob")]

    async def test_start_run_forwards_include_baseline(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        request = _make_request()
        request.include_baseline = False

        await service.start_run_async(request=request)

        init_call = mock_all_registries["scenario_registry"].create_and_initialize_async.await_args
        assert init_call.kwargs["include_baseline"] is False

    async def test_start_run_max_dataset_size_uses_default_config(self, mock_all_registries) -> None:
        """A total override copies the default configuration without mutating it."""
        default_config = DatasetAttackConfiguration(sources=[DatasetSource(name="original")], max_total=100)
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._default_dataset_config = default_config

        service = ScenarioRunService()
        await service.start_run_async(request=_make_request(max_dataset_size=5))

        assert default_config.max_total == 100
        init_call = mock_all_registries["scenario_registry"].create_and_initialize_async.await_args
        assert init_call.kwargs["dataset_overrides"].max_total == 5
        assert "dataset_config" not in init_call.kwargs

    @pytest.mark.parametrize(
        ("limit_args", "expected"),
        [
            ({}, 20),
            ({"max_dataset_size": None}, 20),
            ({"max_dataset_size": ""}, 20),
            ({"max_dataset_size": "default"}, 20),
            ({"max_dataset_size": "all"}, "all"),
            ({"max_dataset_size": 7}, 7),
        ],
    )
    async def test_start_run_resolves_total_limit_async(
        self, *, mock_all_registries: dict[str, Any], limit_args: dict[str, Any], expected: int | str
    ) -> None:
        default_config = DatasetAttackConfiguration(sources=[DatasetSource(name="original")], max_total=20)
        mock_all_registries["scenario_instance"]._default_dataset_config = default_config
        service = ScenarioRunService()
        await service.start_run_async(
            request=RunScenarioRequest(scenario_name="test", target_name="my_target", **limit_args)
        )
        init_call = mock_all_registries["scenario_registry"].create_and_initialize_async.await_args
        config = _apply_mapped_datasets(mock_all_registries)
        assert config.max_total == expected
        saved = init_call.kwargs["initial_metadata"][_svc_mod._LAUNCH_REQUEST_METADATA_KEY]
        assert saved["max_dataset_size"] == (limit_args.get("max_dataset_size") or "default")

    async def test_start_run_dataset_names_preserves_subclass_config_type(self, mock_all_registries) -> None:
        """``dataset_names`` rebuilds the config using the scenario's own DatasetConfiguration subclass.

        Regression: passing ``dataset_names`` via the backend used to construct
        a plain ``DatasetConfiguration``, silently losing subclass behavior
        (e.g. ``EncodingDatasetConfiguration``'s objective shaping).
        """

        # Create a marker subclass so we can verify type preservation without
        # depending on any concrete scenario implementation.
        class _MarkerDatasetConfiguration(DatasetConfiguration):
            pass

        default_config = _MarkerDatasetConfiguration(sources=[DatasetSource(name="original")], max_total=100)
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._default_dataset_config = default_config

        service = ScenarioRunService()
        await service.start_run_async(request=_make_request(dataset_names=["custom_a", "custom_b"], max_dataset_size=3))

        built_config = _apply_mapped_datasets(mock_all_registries)

        # Type is preserved (this is the regression assertion)
        assert type(built_config) is _MarkerDatasetConfiguration
        # And carries the caller-supplied values, not the scenario defaults
        assert built_config.dataset_names == ["custom_a", "custom_b"]
        assert built_config.max_total == 3
        # The original default config is not mutated when a fresh dataset_names is supplied
        assert default_config.dataset_names == ["original"]
        assert default_config.max_total == 100

    async def test_start_run_dataset_names_without_max_dataset_size_preserves_subclass(
        self, mock_all_registries
    ) -> None:
        """``dataset_names`` alone (no ``max_dataset_size``) still preserves the subclass type."""

        class _MarkerDatasetConfiguration(DatasetConfiguration):
            pass

        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._default_dataset_config = _MarkerDatasetConfiguration(
            sources=[DatasetSource(name="original")]
        )

        service = ScenarioRunService()
        await service.start_run_async(request=_make_request(dataset_names=["only_this"]))

        built_config = _apply_mapped_datasets(mock_all_registries)
        assert type(built_config) is _MarkerDatasetConfiguration
        assert built_config.dataset_names == ["only_this"]
        assert built_config.max_total == "all"

    async def test_start_run_dataset_names_preserves_custom_constructor_state_async(
        self, mock_all_registries: dict[str, Any]
    ) -> None:
        """Copy overrides without calling a subclass constructor again."""

        class _RequiresExtraArgConfiguration(DatasetConfiguration):
            def __init__(self, *, required_extra: str, **kwargs: Any) -> None:
                super().__init__(**kwargs)
                self._required_extra = required_extra

        scenario_instance = mock_all_registries["scenario_instance"]
        # Build the default with the required kwarg so introspection succeeds.
        scenario_instance._default_dataset_config = _RequiresExtraArgConfiguration(
            required_extra="seeded", sources=[DatasetSource(name="original")]
        )

        service = ScenarioRunService()
        await service.start_run_async(request=_make_request(dataset_names=["custom"]))
        config = _apply_mapped_datasets(mock_all_registries)
        assert isinstance(config, _RequiresExtraArgConfiguration)
        assert config._required_extra == "seeded"
        assert config.dataset_names == ["custom"]

    async def test_start_run_dataset_filters_new_config(self, mock_all_registries) -> None:
        """``dataset_filters`` with ``dataset_names`` builds a config carrying the filters."""

        class _MarkerDatasetConfiguration(DatasetConfiguration):
            pass

        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._default_dataset_config = _MarkerDatasetConfiguration(
            sources=[DatasetSource(name="original")]
        )

        service = ScenarioRunService()
        await service.start_run_async(
            request=_make_request(
                dataset_names=["custom"],
                max_dataset_size=7,
                dataset_filters={"harm_categories": ["cyber"]},
            )
        )

        built_config = _apply_mapped_datasets(mock_all_registries)
        assert built_config.dataset_names == ["custom"]
        assert built_config.max_total == 7
        assert built_config.filters == {"harm_categories": ["cyber"]}

    async def test_start_run_dataset_filters_updates_default_config(self, mock_all_registries) -> None:
        """``dataset_filters`` with no ``dataset_names`` merges filters into the default config."""
        default_config = DatasetAttackConfiguration(sources=[DatasetSource(name="original")])
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._default_dataset_config = default_config

        service = ScenarioRunService()
        await service.start_run_async(request=_make_request(dataset_filters={"harm_categories": ["cyber"]}))

        built_config = _apply_mapped_datasets(mock_all_registries)
        assert built_config is not default_config
        assert default_config.filters == {}
        assert built_config.filters == {"harm_categories": ["cyber"]}

    async def test_start_run_dataset_names_introspection_failure_raises(self, mock_memory) -> None:
        """Passing ``dataset_names`` against a non-no-arg-instantiable scenario fails fast."""
        # Mirrors test_start_run_scenario_not_no_arg_instantiable_raises but for the dataset_names path.
        mock_scenario_class = MagicMock(
            side_effect=[
                TypeError("missing 1 required positional argument: 'objective_target'"),
            ]
        )
        mock_sr = MagicMock()
        mock_sr.get_class.return_value = mock_scenario_class

        mock_tr = MagicMock()
        mock_tr.instances.get.return_value = MagicMock()
        mock_tr.instances.get_names.return_value = ["my_target"]

        mock_ir = MagicMock()

        with (
            patch(f"{_REGISTRY_PATCH_BASE}.ScenarioRegistry.get_registry_singleton", return_value=mock_sr),
            patch(f"{_REGISTRY_PATCH_BASE}.TargetRegistry.get_registry_singleton", return_value=mock_tr),
            patch(f"{_REGISTRY_PATCH_BASE}.InitializerRegistry.get_registry_singleton", return_value=mock_ir),
        ):
            mapped = _svc_mod.ScenarioConfigurationResolver.resolve_configuration(
                scenario_name="test",
                scenario_class=mock_scenario_class,
                datasets=_make_request(dataset_names=["custom"]).dataset_request,
            )
            assert mapped["dataset_overrides"].sources[0].name == "custom"
            mock_scenario_class.assert_not_called()

    async def test_start_run_max_dataset_size_with_dataset_names_uses_subclass_with_both(
        self, mock_all_registries
    ) -> None:
        """When both ``dataset_names`` and ``max_dataset_size`` are supplied, both flow into the subclass instance."""

        class _MarkerDatasetConfiguration(DatasetConfiguration):
            pass

        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._default_dataset_config = _MarkerDatasetConfiguration(
            sources=[DatasetSource(name="original")], max_total=99
        )

        service = ScenarioRunService()
        await service.start_run_async(request=_make_request(dataset_names=["a", "b"], max_dataset_size=7))

        built_config = _apply_mapped_datasets(mock_all_registries)
        assert type(built_config) is _MarkerDatasetConfiguration
        assert built_config.dataset_names == ["a", "b"]
        assert built_config.max_total == 7

    @pytest.mark.parametrize(
        "watchdog_expires",
        [pytest.param(False, id="normal-observation"), pytest.param(True, id="expired-watchdog")],
    )
    async def test_concurrent_launches_run_one_at_a_time_in_fifo_order_async(
        self, *, mock_all_registries: dict[str, Any], watchdog_expires: bool
    ) -> None:
        """Concurrent launches queue durably and survive non-cancelling observation timeouts."""
        service = ScenarioRunService()
        mock_sr = mock_all_registries["scenario_registry"]
        mock_memory = mock_all_registries["memory"]
        records: dict[str, MagicMock] = {}
        release_events: dict[str, asyncio.Event] = {}
        started_events: dict[str, asyncio.Event] = {}
        handoff_read_started: dict[str, asyncio.Event] = {}
        release_handoff: dict[str, asyncio.Event] = {}
        blocked_handoffs: set[str] = set()
        observation_tasks: set[asyncio.Task[bool]] = set()
        execution_tasks: set[asyncio.Task[Any]] = set()
        started: list[str] = []
        active_count = 0
        max_active_count = 0
        fail_once = {"handoff_read": False, "queued_cancel": False, "active_cancel": False}

        async def _create_scenario_async(*args: object, **kwargs: object) -> MagicMock:
            run_id = f"run-{len(records) + 1}"
            record = _make_db_scenario_result(result_id=run_id, run_state=ScenarioRunState.CREATED)
            records[run_id] = record
            release_events[run_id] = asyncio.Event()
            started_events[run_id] = asyncio.Event()
            handoff_read_started[run_id] = asyncio.Event()
            release_handoff[run_id] = asyncio.Event()
            scenario = MagicMock(spec=Scenario)
            scenario._scenario_result_id = run_id

            async def _run_async() -> None:
                nonlocal active_count, max_active_count
                current_task = asyncio.current_task()
                assert current_task is not None
                execution_tasks.add(current_task)
                active_count += 1
                max_active_count = max(max_active_count, active_count)
                started.append(run_id)
                started_events[run_id].set()
                try:
                    await release_events[run_id].wait()
                except asyncio.CancelledError:
                    raise
                else:
                    record.scenario_run_state = ScenarioRunState.COMPLETED
                finally:
                    active_count -= 1

            scenario.run_async = AsyncMock(side_effect=_run_async)
            return scenario

        async def _get_results_async(*, scenario_result_ids: list[str] | None = None) -> list[MagicMock]:
            if scenario_result_ids is None:
                return list(records.values())
            return [records[run_id] for run_id in scenario_result_ids if run_id in records]

        async def _get_header_async(*, scenario_result_id: str) -> MagicMock | None:
            if fail_once["handoff_read"] and scenario_result_id == "run-2":
                fail_once["handoff_read"] = False
                raise RuntimeError("temporary storage failure")
            if scenario_result_id in blocked_handoffs:
                handoff_read_started[scenario_result_id].set()
                await release_handoff[scenario_result_id].wait()
            return records.get(scenario_result_id)

        def _update_state(*, scenario_result_id: str, scenario_run_state: ScenarioRunState, **_: object) -> None:
            if (
                fail_once["queued_cancel"]
                and scenario_result_id == "run-3"
                and scenario_run_state == ScenarioRunState.CANCELLED
            ):
                fail_once["queued_cancel"] = False
                raise RuntimeError("temporary cancellation persistence failure")
            if (
                fail_once["active_cancel"]
                and scenario_result_id == "run-2"
                and scenario_run_state == ScenarioRunState.CANCELLED
            ):
                fail_once["active_cancel"] = False
                raise RuntimeError("temporary active cancellation persistence failure")
            records[scenario_result_id].scenario_run_state = scenario_run_state

        async def _observe_handoff_async(run_id: str) -> None:
            started_waiter = asyncio.create_task(started_events[run_id].wait())
            observation_tasks.add(started_waiter)
            if watchdog_expires:
                handoff_waiter = asyncio.create_task(handoff_read_started[run_id].wait())
                observation_tasks.add(handoff_waiter)
                await wait_for_completion_async(future=handoff_waiter)
                with pytest.raises(TimeoutError, match="test watchdog expired"):
                    await wait_for_completion_async(future=started_waiter, timeout=0)
                assert not started_waiter.done()
                assert not started_events[run_id].is_set()
                release_handoff[run_id].set()
            await wait_for_completion_async(future=started_waiter)

        mock_sr.create_and_initialize_async = AsyncMock(side_effect=_create_scenario_async)
        mock_memory.get_scenario_results_async = AsyncMock(side_effect=_get_results_async)
        mock_memory.get_scenario_result_header_async = AsyncMock(side_effect=_get_header_async)
        mock_memory.update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.update_scenario_run_state_and_metadata_fields_async = AsyncMock(side_effect=_update_state)

        launch_tasks = [asyncio.create_task(service.start_run_async(request=_make_request())) for _ in range(4)]
        try:
            responses = await wait_for_completion_async(future=asyncio.gather(*launch_tasks))
            first_started_waiter = asyncio.create_task(started_events["run-1"].wait())
            observation_tasks.add(first_started_waiter)
            await wait_for_completion_async(future=first_started_waiter)

            assert [response.scenario_result_id for response in responses] == ["run-1", "run-2", "run-3", "run-4"]
            snapshot = service.get_queue_snapshot()
            assert snapshot.active and snapshot.active.scenario_result_id == "run-1"
            assert [(entry.scenario_result_id, entry.position) for entry in snapshot.queued] == [
                ("run-2", 1),
                ("run-3", 2),
                ("run-4", 3),
            ]
            assert [record.scenario_run_state for record in records.values()] == [
                ScenarioRunState.IN_PROGRESS,
                ScenarioRunState.QUEUED,
                ScenarioRunState.QUEUED,
                ScenarioRunState.QUEUED,
            ]

            if watchdog_expires:
                blocked_handoffs.update({"run-2", "run-4"})
            fail_once["handoff_read"] = True
            release_events["run-1"].set()
            await _observe_handoff_async("run-2")
            fail_once["queued_cancel"] = True
            with pytest.raises(RuntimeError, match="temporary cancellation persistence failure"):
                await service.cancel_run_async(scenario_result_id="run-3")
            assert [entry.scenario_result_id for entry in service.get_queue_snapshot().queued] == ["run-3", "run-4"]
            cancelled = await service.cancel_run_async(scenario_result_id="run-3")
            assert cancelled and cancelled.status == ScenarioRunState.CANCELLED
            assert [(entry.scenario_result_id, entry.position) for entry in service.get_queue_snapshot().queued] == [
                ("run-4", 1)
            ]

            fail_once["active_cancel"] = True
            with pytest.raises(RuntimeError, match="temporary active cancellation persistence failure"):
                await service.cancel_run_async(scenario_result_id="run-2")
            await _observe_handoff_async("run-4")
            assert records["run-2"].scenario_run_state == ScenarioRunState.CANCELLED
            final_task = service._active_tasks["run-4"].task
            assert final_task is not None
            if watchdog_expires:
                with pytest.raises(TimeoutError, match="test watchdog expired"):
                    await wait_for_completion_async(future=final_task, timeout=0)
                assert not final_task.done()
                assert final_task.cancelling() == 0
            release_events["run-4"].set()
            await wait_for_completion_async(future=final_task)

            assert started == ["run-1", "run-2", "run-4"]
            assert max_active_count == 1
            assert not any(fail_once.values())
            assert records["run-1"].scenario_run_state == ScenarioRunState.COMPLETED
            assert records["run-3"].scenario_run_state == ScenarioRunState.CANCELLED
            assert records["run-4"].scenario_run_state == ScenarioRunState.COMPLETED
            assert service.get_queue_snapshot().active is None
            assert service.get_queue_snapshot().queued == []
        finally:
            for event in (*release_events.values(), *release_handoff.values()):
                event.set()
            for task in observation_tasks:
                if not task.done():
                    task.cancel()
            await wait_for_completion_async(
                future=asyncio.gather(*launch_tasks, *observation_tasks, return_exceptions=True)
            )
            # A preparation can finish after teardown's first release pass.
            for event in (*release_events.values(), *release_handoff.values()):
                event.set()
            while True:
                pending_tasks = {
                    active.task
                    for active in service._active_tasks.values()
                    if active.task is not None and not active.task.done()
                } | {task for task in service._handoff_retry_tasks if not task.done()}
                if not pending_tasks:
                    break
                execution_tasks.update(pending_tasks)
                await wait_for_completion_async(future=asyncio.gather(*pending_tasks, return_exceptions=True))
            await wait_for_completion_async(future=asyncio.gather(*execution_tasks, return_exceptions=True))
            await service.close_async()
            assert active_count == 0
            assert all(task.done() for task in (*launch_tasks, *execution_tasks, *observation_tasks))

    async def test_start_run_runs_initializers(self, mock_all_registries) -> None:
        """Test that initializers are run during start_run_async."""
        service = ScenarioRunService()
        mock_ir = mock_all_registries["initializer_registry"]
        mock_init_instance = mock_ir.create_and_configure.return_value

        response = await service.start_run_async(request=_make_request(initializers=["target", "load_datasets"]))

        assert response.status == ScenarioRunState.IN_PROGRESS
        assert mock_init_instance.initialize_async.await_count == 2

    @pytest.mark.usefixtures("reset_finding_fields")
    async def test_start_run_rejects_a_findings_initializer_before_running_any(self, mock_all_registries) -> None:
        """A run that names a FindingsInitializer runs no initializers and leaves the finding fields alone."""

        class ContosoFindingFields(FindingsInitializer):
            def get_finding_fields(self) -> FindingFields:
                return FindingFields(
                    severity=FindingField(key="severity", label="Severity", type="choice", options=[("high", "High")])
                )

        service = ScenarioRunService()
        target_initializer = MagicMock(spec=PyRITInitializer)
        mock_all_registries["initializer_registry"].create_and_configure.side_effect = [
            target_initializer,
            ContosoFindingFields(),
        ]

        with pytest.raises(ValueError, match="'contoso_findings' sets the deployment's finding fields"):
            await service.start_run_async(request=_make_request(initializers=["target", "contoso_findings"]))

        target_initializer.initialize_async.assert_not_awaited()
        assert get_active_finding_fields() is DEFAULT_FINDING_FIELDS

    async def test_start_run_passes_scenario_result_id_for_resume(self, mock_all_registries) -> None:
        """Test that scenario_result_id is passed to the registry for resumption."""
        service = ScenarioRunService()
        mock_sr = mock_all_registries["scenario_registry"]

        mock_all_registries["scenario_instance"]._scenario_result_id = "existing-result-uuid"
        mock_all_registries["memory"].get_scenario_results_async = AsyncMock(
            return_value=[_make_db_scenario_result(result_id="existing-result-uuid")]
        )
        mock_all_registries["memory"].get_scenario_result_header_async = AsyncMock(
            return_value=_make_db_scenario_result(result_id="existing-result-uuid", run_state=ScenarioRunState.FAILED)
        )
        response = await service.start_run_async(request=_make_request(scenario_result_id="existing-result-uuid"))

        assert response.status == ScenarioRunState.IN_PROGRESS
        call = mock_sr.create_and_initialize_async.await_args
        assert call.args[0] == "foundry.red_team_agent"
        assert call.kwargs["scenario_result_id"] == "existing-result-uuid"
        assert response.scenario_result_id == "existing-result-uuid"

    async def test_start_run_omits_scenario_result_id_when_none(self, mock_all_registries) -> None:
        """Test that scenario_result_id is None when not provided in the request."""
        service = ScenarioRunService()
        mock_sr = mock_all_registries["scenario_registry"]

        await service.start_run_async(request=_make_request())

        call = mock_sr.create_and_initialize_async.await_args
        assert call.args[0] == "foundry.red_team_agent"
        assert call.kwargs["scenario_result_id"] is None

    async def test_start_run_keeps_event_loop_responsive(self, mock_all_registries) -> None:
        """A database await in initialization does not block the backend loop."""
        service = ScenarioRunService()
        started = asyncio.Event()
        release = asyncio.Event()
        backend_loop = asyncio.get_running_loop()

        async def _slow_prepare_async(*, request: Any) -> Any:
            assert asyncio.get_running_loop() is backend_loop
            started.set()
            await release.wait()
            return _svc_mod._PreparedRun(scenario=mock_all_registries["scenario_instance"])

        with patch.object(service, "_prepare_run_async", _slow_prepare_async):
            task = asyncio.create_task(service.start_run_async(request=_make_request()))
            try:
                await wait_for_event_async(event=started, tasks=[task])
                await asyncio.wait_for(asyncio.sleep(0), TEST_WATCHDOG_SECONDS)
                assert not task.done()
            finally:
                release.set()
                await wait_for_completion_async(future=task)

    async def test_start_run_background_task_survives_handoff(self, mock_all_registries) -> None:
        """The background task must outlive start_run_async and actually execute the run."""
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        executed = asyncio.Event()

        async def _run_async() -> None:
            executed.set()

        scenario_instance.run_async = _run_async

        response = await service.start_run_async(request=_make_request())

        await asyncio.wait_for(executed.wait(), timeout=TEST_WATCHDOG_SECONDS)
        assert executed.is_set()
        assert response.status == ScenarioRunState.IN_PROGRESS

    async def test_start_run_marks_abandoned_prepare_cancelled(self, mock_all_registries) -> None:
        """A preparation that finishes after its caller left must not sit in CREATED forever."""
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._scenario_result_id = "abandoned-id"
        started = asyncio.Event()
        release = asyncio.Event()

        async def _slow_prepare_async(*, request: Any) -> Any:
            started.set()
            await release.wait()
            return _svc_mod._PreparedRun(scenario=scenario_instance)

        with patch.object(service, "_prepare_run_async", _slow_prepare_async):
            with patch.object(service._memory, "try_update_scenario_run_state_async") as update_state:
                task = asyncio.create_task(service.start_run_async(request=_make_request()))
                await wait_for_event_async(event=started, tasks=[task])
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

                assert service.has_active_work()
                release.set()
                await asyncio.wait_for(asyncio.gather(*service._abandoned_prepare_tasks), TEST_WATCHDOG_SECONDS)
                assert not service.has_active_work()
                scenario_instance.run_async.assert_not_awaited()
                update_state.assert_called_once()
                assert update_state.call_args.kwargs["scenario_result_id"] == "abandoned-id"
                assert update_state.call_args.kwargs["scenario_run_state"] == ScenarioRunState.CANCELLED
                assert update_state.call_args.kwargs["expected_states"] == {
                    ScenarioRunState.CREATED,
                    ScenarioRunState.IN_PROGRESS,
                    ScenarioRunState.QUEUED,
                }

    async def test_start_run_marks_prepare_cancelled_when_it_finishes_before_cancellation_lands(
        self, mock_all_registries
    ) -> None:
        """Cancellation after preparation finishes must still terminalize the abandoned run."""
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._scenario_result_id = "raced-id"

        async def _instant_prepare_async(*, request: Any) -> Any:
            return _svc_mod._PreparedRun(scenario=scenario_instance)

        async def _complete_then_cancel_async(awaitable):
            # The preparation finishes, then the cancellation lands: the exact ordering that
            # leaves ``prepare_task.done()`` True inside the handler.
            await awaitable
            raise asyncio.CancelledError

        with patch.object(service, "_prepare_run_async", _instant_prepare_async):
            with patch("asyncio.shield", _complete_then_cancel_async):
                with patch.object(service._memory, "try_update_scenario_run_state_async") as update_state:
                    with pytest.raises(asyncio.CancelledError):
                        await service.start_run_async(request=_make_request())
                    await asyncio.wait_for(asyncio.gather(*service._abandoned_prepare_tasks), TEST_WATCHDOG_SECONDS)

        update_state.assert_called_once()
        assert update_state.call_args.kwargs["scenario_result_id"] == "raced-id"
        assert update_state.call_args.kwargs["scenario_run_state"] == ScenarioRunState.CANCELLED
        assert update_state.call_args.kwargs["expected_states"] == {
            ScenarioRunState.CREATED,
            ScenarioRunState.IN_PROGRESS,
            ScenarioRunState.QUEUED,
        }

    @pytest.mark.parametrize("phase", ["persisted-read", "active-write", "queued-write"])
    async def test_cancellation_before_admission_retains_cleanup_async(
        self, mock_all_registries: dict[str, Any], phase: str
    ) -> None:
        service = ScenarioRunService()
        memory = mock_all_registries["memory"]
        scenario = mock_all_registries["scenario_instance"]
        run_id = scenario._scenario_result_id
        record = mock_all_registries["db_result"]
        assert isinstance(record, MagicMock)
        record.scenario_run_state = ScenarioRunState.FAILED
        memory.get_scenario_result_header_async.return_value = record
        entered, release, cleanup_entered, cleanup_release = (asyncio.Event() for _ in range(4))

        async def prepare_async(*, request: RunScenarioRequest) -> _svc_mod._PreparedRun:
            record.scenario_run_state = ScenarioRunState.CREATED
            return _svc_mod._PreparedRun(scenario=scenario)

        async def get_header_async(**_: object) -> MagicMock:
            if phase == "persisted-read" and record.scenario_run_state == ScenarioRunState.CREATED:
                entered.set()
                await release.wait()
            return record

        async def update_state_async(*, scenario_run_state: ScenarioRunState, **_: object) -> None:
            record.scenario_run_state = scenario_run_state
            if phase in {"active-write", "queued-write"}:
                entered.set()
                await release.wait()

        async def cleanup_async(*, expected_states: set[ScenarioRunState], **_: object) -> bool:
            cleanup_entered.set()
            await cleanup_release.wait()
            assert record.scenario_run_state in expected_states
            record.scenario_run_state = ScenarioRunState.CANCELLED
            return True

        if phase == "queued-write":
            service._active_scenario_result_id = "other-run"
        with (
            patch.object(service, "_prepare_run_async", side_effect=prepare_async),
            patch.object(memory, "get_scenario_result_header_async", side_effect=get_header_async),
            patch.object(memory, "update_scenario_run_state_and_metadata_fields_async", side_effect=update_state_async),
            patch.object(memory, "try_update_scenario_run_state_async", side_effect=cleanup_async),
        ):
            start = asyncio.create_task(service.start_run_async(request=_make_request(scenario_result_id=run_id)))
            try:
                await wait_for_event_async(event=entered, tasks=[start])
                start.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=start)
                await asyncio.wait_for(cleanup_entered.wait(), TEST_WATCHDOG_SECONDS)
                assert service.has_active_work()
                assert service._preparation_lock.locked()
                assert run_id in service._preparing_run_ids
                assert not service._active_tasks
                assert not service._queued_runs
                scenario.run_async.assert_not_awaited()
                cleanup_release.set()
                await asyncio.wait_for(asyncio.gather(*service._abandoned_prepare_tasks), TEST_WATCHDOG_SECONDS)
                assert record.scenario_run_state == ScenarioRunState.CANCELLED
                assert run_id not in service._preparing_run_ids
                assert not service._preparation_lock.locked()
            finally:
                release.set()
                cleanup_release.set()
                await settle_tasks_async(start, *service._abandoned_prepare_tasks)
                service._active_scenario_result_id = None
                await service.shutdown_async()

    @pytest.mark.parametrize("queued", [False, True])
    async def test_cancellation_after_admission_preserves_scheduler_ownership_async(
        self, mock_all_registries: dict[str, Any], queued: bool
    ) -> None:
        service = ScenarioRunService()
        scenario = mock_all_registries["scenario_instance"]
        run_id = scenario._scenario_result_id
        entered, release, execution_release = (asyncio.Event() for _ in range(3))
        original_response = service.get_run_from_storage_async

        async def read_response_async(**kwargs: Any) -> Any:
            entered.set()
            await release.wait()
            return await original_response(**kwargs)

        if queued:
            service._active_scenario_result_id = "other-run"
        scenario.run_async.side_effect = execution_release.wait
        with patch.object(service, "get_run_from_storage_async", side_effect=read_response_async):
            start = asyncio.create_task(service.start_run_async(request=_make_request()))
            try:
                await wait_for_event_async(event=entered, tasks=[start])
                start.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=start)
                await asyncio.wait_for(asyncio.gather(*service._abandoned_prepare_tasks), TEST_WATCHDOG_SECONDS)
                service._memory.try_update_scenario_run_state_async.assert_not_awaited()
                if queued:
                    assert [run.scenario_result_id for run in service._queued_runs] == [run_id]
                else:
                    assert run_id in service._active_tasks
                assert not service._preparation_lock.locked()
            finally:
                release.set()
                execution_release.set()
                await settle_tasks_async(start)
                if queued:
                    service._active_scenario_result_id = None
                await service.shutdown_async()

    async def test_start_run_does_not_run_a_scenario_cancelled_during_initialization(self, mock_all_registries) -> None:
        """A run appears in the run list as soon as it is stored, so it can be cancelled mid-init."""
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._scenario_result_id = "cancelled-during-init"

        async def _prepare_async(*, request: Any) -> Any:
            return _svc_mod._PreparedRun(scenario=scenario_instance)

        cancelled = _make_db_scenario_result(result_id="cancelled-during-init", run_state=ScenarioRunState.CANCELLED)
        mock_all_registries["memory"].get_scenario_results_async = AsyncMock(return_value=[cancelled])
        mock_all_registries["memory"].get_scenario_result_header_async = AsyncMock(return_value=cancelled)
        with patch.object(service, "_prepare_run_async", _prepare_async):
            with patch.object(service, "_execute_run_async") as execute:
                response = await service.start_run_async(request=_make_request())

        assert response.status == ScenarioRunState.CANCELLED
        execute.assert_not_called()
        assert "cancelled-during-init" not in service._active_tasks

    async def test_start_run_resumes_a_run_that_was_already_cancelled(self, mock_all_registries) -> None:
        """Resuming a cancelled run is deliberate, so its starting state must not look like a cancel."""
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._scenario_result_id = "resumed-cancelled"

        async def _prepare_async(*, request: Any) -> Any:
            return _svc_mod._PreparedRun(scenario=scenario_instance)

        cancelled = _make_db_scenario_result(result_id="resumed-cancelled", run_state=ScenarioRunState.CANCELLED)
        mock_all_registries["memory"].get_scenario_results_async = AsyncMock(return_value=[cancelled])
        mock_all_registries["memory"].get_scenario_result_header_async = AsyncMock(return_value=cancelled)

        with patch.object(service, "_prepare_run_async", _prepare_async):
            with patch.object(service, "_execute_run_async") as execute:
                response = await service.start_run_async(request=_make_request(scenario_result_id="resumed-cancelled"))

        execute.assert_called_once()
        assert "resumed-cancelled" in service._active_tasks
        # The stored row is still CANCELLED until the scenario moves it on; what matters is
        # that the resume was not mistaken for a cancellation and actually started.
        assert response.scenario_result_id == "resumed-cancelled"

    async def test_start_run_honours_a_cancel_that_lands_while_a_failed_run_initializes(
        self, mock_all_registries
    ) -> None:
        """A run that was not already cancelled must still respect a cancel during preparation."""
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._scenario_result_id = "cancelled-mid-init"

        async def _prepare_async(*, request: Any) -> Any:
            mock_all_registries["memory"].get_scenario_result_header_async.return_value = cancelled
            return _svc_mod._PreparedRun(scenario=scenario_instance)

        cancelled = _make_db_scenario_result(result_id="cancelled-mid-init", run_state=ScenarioRunState.CANCELLED)
        failed = _make_db_scenario_result(result_id="cancelled-mid-init", run_state=ScenarioRunState.FAILED)
        mock_all_registries["memory"].get_scenario_results_async = AsyncMock(return_value=[cancelled])
        # The pre-preparation read sees a live run; cancellation lands during initialization.
        mock_all_registries["memory"].get_scenario_result_header_async = AsyncMock(return_value=failed)

        with patch.object(service, "_prepare_run_async", _prepare_async):
            with patch.object(service, "_execute_run_async") as execute:
                response = await service.start_run_async(request=_make_request(scenario_result_id="cancelled-mid-init"))

        assert response.status == ScenarioRunState.CANCELLED
        execute.assert_not_called()

    async def test_start_run_reads_one_header_and_one_returned_summary_for_a_fresh_run(
        self, mock_all_registries: dict[str, Any]
    ) -> None:
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._scenario_result_id = "fresh-id"

        async def _prepare_async(*, request: Any) -> Any:
            return _svc_mod._PreparedRun(scenario=scenario_instance)

        with patch.object(service, "_prepare_run_async", _prepare_async):
            with patch.object(service, "_execute_run_async"):
                await service.start_run_async(request=_make_request())

        memory = mock_all_registries["memory"]
        memory.get_scenario_result_header_async.assert_awaited_once_with(scenario_result_id="fresh-id")
        memory.get_scenario_results_async.assert_awaited_once_with(scenario_result_ids=["fresh-id"])

    async def test_start_run_failure_does_not_report_a_cancellation(self, mock_all_registries, caplog) -> None:
        service = ScenarioRunService()

        async def _failing_prepare_async(*, request: Any) -> Any:
            raise ValueError("Scenario 'nope' not found")

        with patch.object(service, "_prepare_run_async", _failing_prepare_async):
            with caplog.at_level(logging.WARNING):
                with pytest.raises(ValueError, match="not found"):
                    await service.start_run_async(request=_make_request())

        assert "cancelled" not in caplog.text.lower()

    async def test_start_run_cleanup_failure_still_propagates_cancellation(self, mock_all_registries) -> None:
        """Cleanup failures are logged and reported at shutdown, not to the cancelled caller."""
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._scenario_result_id = "raced-id"

        async def _instant_prepare_async(*, request: Any) -> Any:
            return _svc_mod._PreparedRun(scenario=scenario_instance)

        async def _complete_then_cancel_async(awaitable):
            await awaitable
            raise asyncio.CancelledError

        with patch.object(service, "_prepare_run_async", _instant_prepare_async):
            with patch("asyncio.shield", _complete_then_cancel_async):
                with patch.object(
                    service, "_release_abandoned_prepare_async", side_effect=RuntimeError("cleanup exploded")
                ):
                    with pytest.raises(asyncio.CancelledError):
                        await service.start_run_async(request=_make_request())
                    await settle_tasks_async(*service._abandoned_prepare_tasks)
        with pytest.raises(ExceptionGroup, match="shutdown transitions") as caught:
            await service.shutdown_async()
        assert str(caught.value.exceptions[0]) == "cleanup exploded"

    async def test_start_run_serializes_after_abandoned_prepare(self, mock_all_registries) -> None:
        """A cancelled start holds the gate through preparation and result cleanup."""
        service = ScenarioRunService()
        started = asyncio.Event()
        release = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        second_waiting = asyncio.Event()
        second_prepared = asyncio.Event()
        preparations = 0

        async def _prepare_async(*, request: Any) -> Any:
            nonlocal preparations
            preparations += 1
            if preparations == 1:
                started.set()
                await release.wait()
            else:
                second_prepared.set()
            return _svc_mod._PreparedRun(scenario=mock_all_registries["scenario_instance"])

        async def _cleanup_async(**kwargs: Any) -> bool:
            cleanup_started.set()
            await release_cleanup.wait()
            return True

        async def _second_start_async() -> Any:
            second_waiting.set()
            return await service.start_run_async(request=_make_request())

        with (
            patch.object(service, "_prepare_run_async", _prepare_async),
            patch.object(service._memory, "try_update_scenario_run_state_async", side_effect=_cleanup_async),
        ):
            first = asyncio.create_task(service.start_run_async(request=_make_request()))
            try:
                await wait_for_event_async(event=started, tasks=[first])
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=first)
                second = asyncio.create_task(_second_start_async())
                await wait_for_event_async(event=second_waiting, tasks=[second])
                assert preparations == 1
                release.set()
                await asyncio.wait_for(cleanup_started.wait(), TEST_WATCHDOG_SECONDS)
                assert service.has_active_work()
                assert service._preparation_lock.locked()
                assert not second_prepared.is_set()
                release_cleanup.set()
                await wait_for_completion_async(future=second)
                assert preparations == 2
            finally:
                release.set()
                release_cleanup.set()
                await service.shutdown_async()

    async def test_normal_preparations_are_serialized_async(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        entered, release, second_waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()
        order: list[str] = []

        async def prepare_async(*, request: RunScenarioRequest) -> _svc_mod._PreparedRun:
            order.append(request.scenario_name)
            if len(order) == 1:
                entered.set()
                await release.wait()
            return _svc_mod._PreparedRun(scenario=mock_all_registries["scenario_instance"])

        async def second_async() -> Any:
            second_waiting.set()
            return await service.start_run_async(request=_make_request(scenario_name="second"))

        with (
            patch.object(service, "_prepare_run_async", side_effect=prepare_async),
            patch.object(service, "_schedule_prepared_run_async", new_callable=AsyncMock),
        ):
            first = asyncio.create_task(service.start_run_async(request=_make_request(scenario_name="first")))
            second: asyncio.Task[Any] | None = None
            try:
                await wait_for_event_async(event=entered, tasks=[first])
                second = asyncio.create_task(second_async())
                await wait_for_event_async(event=second_waiting, tasks=[second])
                assert order == ["first"]
                release.set()
                await asyncio.wait_for(asyncio.gather(first, second), TEST_WATCHDOG_SECONDS)
                assert order == ["first", "second"]
                assert not service.has_active_work()
            finally:
                release.set()
                await settle_tasks_async(first, *([second] if second else []))

    @pytest.mark.parametrize("stage", ["introspection", "initializer"])
    @pytest.mark.parametrize("cancelled", [False, True])
    async def test_blocking_construction_keeps_backend_responsive_async(
        self, mock_all_registries, stage: str, cancelled: bool
    ) -> None:
        service = ScenarioRunService()
        entered = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        backend_thread = threading.get_ident()
        registry = mock_all_registries["initializer_registry"]
        initializer = registry.create_and_configure.return_value

        def construct(*args: Any, **kwargs: Any) -> Any:
            assert threading.get_ident() != backend_thread
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(TEST_WATCHDOG_SECONDS):
                raise TimeoutError("Construction was not released.")
            return initializer if stage == "initializer" else mock_all_registries["scenario_instance"]

        async def initialize_async() -> None:
            assert asyncio.get_running_loop() is loop

        initializer.initialize_async.side_effect = initialize_async
        constructor = registry.create_and_configure if stage == "initializer" else mock_all_registries["scenario_class"]
        constructor.side_effect = construct
        task = asyncio.create_task(
            service.start_run_async(
                request=_make_request(
                    initializers=["target"] if stage == "initializer" else None,
                    techniques=["single_turn"] if stage == "introspection" else None,
                )
            )
        )
        try:
            await wait_for_event_async(event=entered, tasks=[task])
            assert service.has_active_work()
            assert not task.done()
            if cancelled:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=task)
                assert service.has_active_work()
                assert service._preparation_lock.locked()
            release.set()
            if cancelled:
                await asyncio.wait_for(asyncio.gather(*service._abandoned_prepare_tasks), TEST_WATCHDOG_SECONDS)
                mock_all_registries["scenario_instance"].run_async.assert_not_awaited()
            else:
                await wait_for_completion_async(future=task)
            if stage == "initializer":
                initializer.initialize_async.assert_awaited_once()
        finally:
            release.set()
            await drain_tasks_async(task)
            await service.shutdown_async()

    @pytest.mark.parametrize(
        "state",
        [ScenarioRunState.CREATED, ScenarioRunState.FAILED, ScenarioRunState.CANCELLED, ScenarioRunState.COMPLETED],
    )
    async def test_abandoned_success_preserves_terminal_state_async(
        self, mock_all_registries, state: ScenarioRunState
    ) -> None:
        service = ScenarioRunService()
        entered, release = asyncio.Event(), asyncio.Event()
        record = _make_db_scenario_result(run_state=state)

        async def prepare_async(*, request: RunScenarioRequest) -> _svc_mod._PreparedRun:
            entered.set()
            await release.wait()
            return _svc_mod._PreparedRun(scenario=mock_all_registries["scenario_instance"])

        async def update_async(
            *, expected_states: set[ScenarioRunState], scenario_run_state: ScenarioRunState, **_: Any
        ) -> bool:
            if record.scenario_run_state not in expected_states:
                return False
            record.scenario_run_state = scenario_run_state
            return True

        with (
            patch.object(service, "_prepare_run_async", side_effect=prepare_async),
            patch.object(service._memory, "try_update_scenario_run_state_async", side_effect=update_async),
        ):
            task = asyncio.create_task(service.start_run_async(request=_make_request()))
            await wait_for_event_async(event=entered, tasks=[task])
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=task)
            release.set()
            await asyncio.wait_for(asyncio.gather(*service._abandoned_prepare_tasks), TEST_WATCHDOG_SECONDS)
        assert record.scenario_run_state == (ScenarioRunState.CANCELLED if state == ScenarioRunState.CREATED else state)
        mock_all_registries["scenario_instance"].run_async.assert_not_awaited()
        assert not service.has_active_work()

    async def test_abandoned_failure_is_retrieved_and_logged_async(self, mock_all_registries, caplog) -> None:
        service = ScenarioRunService()
        entered, release = asyncio.Event(), asyncio.Event()

        async def prepare_async(*, request: RunScenarioRequest) -> _svc_mod._PreparedRun:
            entered.set()
            await release.wait()
            raise ValueError("failed retained initialization")

        with patch.object(service, "_prepare_run_async", side_effect=prepare_async):
            task = asyncio.create_task(service.start_run_async(request=_make_request()))
            await wait_for_event_async(event=entered, tasks=[task])
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=task)
            release.set()
            await asyncio.wait_for(asyncio.gather(*service._abandoned_prepare_tasks), TEST_WATCHDOG_SECONDS)
        assert "failed retained initialization" in caplog.text
        service._memory.try_update_scenario_run_state_async.assert_not_awaited()
        assert not service.has_active_work()

    async def test_duplicate_resume_rejected_until_abandoned_cleanup_finishes_async(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        entered, release, cleanup_entered, release_cleanup = (asyncio.Event() for _ in range(4))
        run_id = "sr-uuid-1"
        service._memory.get_scenario_result_header_async.return_value = _make_db_scenario_result(
            result_id=run_id, run_state=ScenarioRunState.FAILED
        )

        async def prepare_async(*, request: RunScenarioRequest) -> _svc_mod._PreparedRun:
            entered.set()
            await release.wait()
            return _svc_mod._PreparedRun(scenario=mock_all_registries["scenario_instance"])

        async def cleanup_async(**kwargs: Any) -> bool:
            cleanup_entered.set()
            await release_cleanup.wait()
            return True

        with (
            patch.object(service, "_prepare_run_async", side_effect=prepare_async) as prepare,
            patch.object(service._memory, "try_update_scenario_run_state_async", side_effect=cleanup_async),
        ):
            task = asyncio.create_task(service.start_run_async(request=_make_request(scenario_result_id=run_id)))
            try:
                await wait_for_event_async(event=entered, tasks=[task])
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=task)
                release.set()
                await asyncio.wait_for(cleanup_entered.wait(), TEST_WATCHDOG_SECONDS)
                assert run_id in service._preparing_run_ids
                assert service.has_active_work()
                with pytest.raises(ScenarioRunConflictError, match="scheduled or initializing"):
                    await service.start_run_async(request=_make_request(scenario_result_id=run_id))
                with pytest.raises(ScenarioRunConflictError, match="scheduled or initializing"):
                    await service.resume_run_async(scenario_result_id=run_id)
                prepare.assert_awaited_once()
            finally:
                release.set()
                release_cleanup.set()
                await asyncio.wait_for(service.shutdown_async(), TEST_WATCHDOG_SECONDS)
        assert run_id not in service._preparing_run_ids
        assert not service.has_active_work()

    async def test_waiting_preparation_rechecks_shutdown_admission_async(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        entered, release, second_entered, stopped = (asyncio.Event() for _ in range(4))
        original_stop = service.stop_admission

        async def prepare_async(*, request: RunScenarioRequest) -> _svc_mod._PreparedRun:
            entered.set()
            await release.wait()
            return _svc_mod._PreparedRun(scenario=mock_all_registries["scenario_instance"])

        async def second_async() -> Any:
            second_entered.set()
            return await service.start_run_async(request=_make_request())

        def stop() -> None:
            original_stop()
            stopped.set()

        with (
            patch.object(service, "_prepare_run_async", side_effect=prepare_async) as prepare,
            patch.object(service, "stop_admission", side_effect=stop),
        ):
            first = asyncio.create_task(service.start_run_async(request=_make_request()))
            await wait_for_event_async(event=entered, tasks=[first])
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=first)
            second = asyncio.create_task(second_async())
            await wait_for_event_async(event=second_entered, tasks=[second])
            shutdown = asyncio.create_task(service.shutdown_async())
            try:
                await wait_for_event_async(event=stopped, tasks=[shutdown])
                assert not second.done()
                assert not shutdown.done()
                release.set()
                with pytest.raises(RuntimeError, match="scheduling is stopping"):
                    await wait_for_completion_async(future=second)
                await wait_for_completion_async(future=shutdown)
                prepare.assert_awaited_once()
                assert not service.has_active_work()
            finally:
                release.set()
                await settle_tasks_async(first, second, shutdown)

    async def test_initialization_tasks_stay_on_live_backend_loop(self, mock_all_registries) -> None:
        """Preparation does not drain or cancel unrelated tasks on the live loop."""
        service = ScenarioRunService()
        release = asyncio.Event()
        child_started = asyncio.Event()
        children: list[asyncio.Task[None]] = []

        async def _child_async() -> None:
            child_started.set()
            await release.wait()

        async def _prepare_async(*, request: Any) -> Any:
            children.append(asyncio.create_task(_child_async()))
            return _svc_mod._PreparedRun(scenario=mock_all_registries["scenario_instance"])

        with patch.object(service, "_prepare_run_async", _prepare_async):
            try:
                await asyncio.wait_for(service.start_run_async(request=_make_request()), TEST_WATCHDOG_SECONDS)
                await asyncio.wait_for(child_started.wait(), TEST_WATCHDOG_SECONDS)
                assert len(children) == 1 and not children[0].done()
            finally:
                release.set()
                await asyncio.wait_for(asyncio.gather(*children), TEST_WATCHDOG_SECONDS)
                await service.shutdown_async()

    async def test_start_run_propagates_prepare_failure(self, mock_all_registries) -> None:
        """Preparation failures must reach the caller."""
        service = ScenarioRunService()

        async def _failing_prepare_async(*, request: Any) -> Any:
            raise ValueError("boom")

        with patch.object(service, "_prepare_run_async", _failing_prepare_async):
            with pytest.raises(ValueError, match="boom"):
                await service.start_run_async(request=_make_request())

    async def test_start_run_rejects_missing_result_id(self, mock_all_registries) -> None:
        """A prepared scenario must provide a result ID."""
        service = ScenarioRunService()
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._scenario_result_id = None

        with pytest.raises(ValueError, match="did not produce a scenario_result_id"):
            await service.start_run_async(request=_make_request())

    async def test_start_run_rejects_unpersisted_initialized_scenario(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        mock_all_registries["memory"].get_scenario_result_header_async.return_value = None

        with (
            patch.object(service, "_enqueue_run_async", new_callable=AsyncMock) as enqueue,
            pytest.raises(RuntimeError, match="was not persisted during initialization"),
        ):
            await service.start_run_async(request=_make_request())

        enqueue.assert_not_awaited()
        mock_all_registries["scenario_instance"].run_async.assert_not_awaited()
        mock_all_registries["memory"].get_scenario_results_async.assert_not_awaited()

    async def test_start_run_rejects_changed_resume_id_before_execution_async(
        self, mock_all_registries: dict[str, Any]
    ) -> None:
        service = ScenarioRunService()
        memory = mock_all_registries["memory"]
        memory.get_scenario_result_header_async.return_value = _make_db_scenario_result(
            result_id="saved-id", run_state=ScenarioRunState.FAILED
        )
        with (
            patch.object(service, "_enqueue_run_async", new_callable=AsyncMock) as enqueue,
            pytest.raises(ValueError, match="changed the saved result ID"),
        ):
            await service.start_run_async(request=_make_request(scenario_result_id="saved-id"))

        enqueue.assert_not_awaited()
        mock_all_registries["scenario_instance"].run_async.assert_not_awaited()
        memory.get_scenario_results_async.assert_not_awaited()

    async def test_start_run_rejects_invalid_header_before_execution_async(
        self, mock_all_registries: dict[str, Any]
    ) -> None:
        service = ScenarioRunService()
        mock_all_registries["memory"].get_scenario_result_header_async.side_effect = ValueError(
            "Invalid persisted scenario identity"
        )

        with (
            patch.object(service, "_enqueue_run_async", new_callable=AsyncMock) as enqueue,
            pytest.raises(ValueError, match="Invalid persisted scenario identity"),
        ):
            await service.start_run_async(request=_make_request())

        enqueue.assert_not_awaited()
        mock_all_registries["scenario_instance"].run_async.assert_not_awaited()
        mock_all_registries["memory"].get_scenario_results_async.assert_not_awaited()

    async def test_start_run_executes_successfully(self, mock_all_registries) -> None:
        """The scheduler starts an initialized scenario."""
        service = ScenarioRunService()
        released = asyncio.Event()

        async def _run_async() -> None:
            released.set()

        mock_all_registries["scenario_instance"].run_async = _run_async

        await service.start_run_async(request=_make_request())
        await asyncio.wait_for(released.wait(), timeout=TEST_WATCHDOG_SECONDS)
        await asyncio.sleep(0)

    @pytest.mark.parametrize("queued", [False, True])
    async def test_resume_reads_attacks_only_for_returned_summary_async(
        self, *, mock_all_registries: dict[str, Any], queued: bool
    ) -> None:
        attack = AttackResult(
            conversation_id="failed-conversation",
            objective="test objective",
            outcome=AttackOutcome.ERROR,
            error_message="429 Too Many Requests",
            error_type="RateLimitError",
            total_retries=1,
            retry_events=[RetryEvent(attempt_number=1, exception_type="RateLimitError", exception_message="429")],
        )
        stored = make_scenario_result(
            scenario_run_state=ScenarioRunState.FAILED,
            attack_results={"direct": [attack]},
        )
        run_id = str(stored.id)
        memory = mock_all_registries["memory"]
        memory.get_scenario_result_header_async.return_value = stored.model_copy(update={"attack_results": {}})
        memory.get_scenario_results_async.return_value = [stored]
        mock_all_registries["scenario_instance"]._scenario_result_id = run_id
        service = ScenarioRunService()
        if queued:
            service._active_scenario_result_id = "other-run"
        try:
            with patch.object(service, "_execute_run_async", new_callable=AsyncMock):
                response = await service.start_run_async(request=_make_request(scenario_result_id=run_id))

            memory.get_scenario_results_async.assert_awaited_once_with(scenario_result_ids=[run_id])
            assert response.failed_attacks[0].error_message == "429 Too Many Requests"
            assert response.total_retries == 1
            assert response.attack_retries[0].retries == attack.retry_events
            assert response.queue_position == (1 if queued else None)
        finally:
            service._active_scenario_result_id = None
            await service.shutdown_async()


class TestScenarioRunServiceGetRun:
    "Tests for ScenarioRunService.get_run_async."

    async def test_get_run_keeps_live_snapshot_across_storage_await(self, mock_memory: MagicMock) -> None:
        db_result = make_scenario_result(attack_results={}, scenario_run_state=ScenarioRunState.IN_PROGRESS)
        run_id = str(db_result.id)
        service = ScenarioRunService()
        active = _svc_mod._ActiveTask(scenario_result_id=run_id, error="captured error")
        service._active_tasks[run_id] = active
        service._queued_runs.append(active)
        service._active_scenario_result_id = "previous-run"
        entered = asyncio.Event()
        release = asyncio.Event()

        async def get_results_async(*, scenario_result_ids: list[str]) -> list[ScenarioResult]:
            assert scenario_result_ids == [run_id]
            entered.set()
            await release.wait()
            return [db_result]

        mock_memory.get_scenario_results_async.side_effect = get_results_async
        task = asyncio.create_task(service.get_run_async(scenario_result_id=run_id))
        try:
            await wait_for_event_async(event=entered, tasks=[task])
            active.error = "later error"
            service._queued_runs.clear()
            service._active_scenario_result_id = run_id
            release.set()
            fetched = await wait_for_completion_async(future=task)

            assert fetched is not None
            assert fetched.error == "captured error"
            assert fetched.queue_position == 1
            assert fetched.active_scenario_result_id == "previous-run"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            service._queued_runs.clear()
            service._active_scenario_result_id = None
            await service.close_async()

    async def test_get_run_returns_none_for_unknown_id(self, mock_memory) -> None:
        "Test that get_run_async returns None for non-existent run."
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[])
        service = ScenarioRunService()
        result = await service.get_run_async(scenario_result_id="nonexistent-id")
        assert result is None

    async def test_get_run_returns_existing_run(self, mock_memory) -> None:
        "Test that get_run_async returns a run from the database."
        db_result = _make_db_scenario_result(result_id="sr-123", run_state=ScenarioRunState.IN_PROGRESS)
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id="sr-123")

        assert fetched is not None
        assert fetched.scenario_result_id == "sr-123"
        assert fetched.scenario_name == "foundry.red_team_agent"
        assert fetched.status == ScenarioRunState.IN_PROGRESS

    async def test_get_run_maps_typed_scenario_result_state(self, mock_memory) -> None:
        """Test the service boundary with a real ScenarioResult domain model."""
        db_result = make_scenario_result(
            scenario_name="foundry.red_team_agent",
            attack_results={},
            scenario_run_state=ScenarioRunState.FAILED,
            error_message="Scenario failed",
            error_type="RuntimeError",
        )
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id=str(db_result.id))

        assert fetched is not None
        assert fetched.status is ScenarioRunState.FAILED
        assert fetched.error == "Scenario failed"
        assert fetched.error_type == "RuntimeError"

    @pytest.mark.parametrize(
        ("raw_plan", "expected_registry_name", "expected_total", "expected_planned_total", "expected_warning"),
        [
            (
                ScenarioRunPlan(
                    scenario_registry_name="registered.scenario",
                    atomic_groups=[
                        ScenarioRunPlanAtomicGroup(
                            id="group-1",
                            atomic_attack_name="legacy attack",
                            display_group="Attack",
                            technique_eval_hash="eval",
                            seed_group_ids=["seed-1"],
                        )
                    ],
                    seed_groups=[
                        ScenarioRunPlanSeedGroup(
                            id="seed-1",
                            objective_sha256=to_sha256("objective"),
                            objective="objective",
                        )
                    ],
                ).model_dump(mode="json"),
                "registered.scenario",
                1,
                True,
                False,
            ),
            (None, None, 1, False, False),
            ({"version": 2, "atomic_groups": [], "seed_groups": []}, None, 1, False, True),
            ({"version": 1, "atomic_groups": "malformed", "seed_groups": []}, None, 1, False, True),
        ],
        ids=["valid", "legacy", "forward-version", "malformed"],
    )
    async def test_get_run_detail_preserves_readability_across_plan_metadata(
        self,
        mock_memory,
        caplog: pytest.LogCaptureFixture,
        raw_plan: dict[str, Any] | None,
        expected_registry_name: str | None,
        expected_total: int,
        expected_planned_total: bool,
        expected_warning: bool,
    ) -> None:
        metadata = {SCENARIO_RUN_PLAN_METADATA_KEY: raw_plan} if raw_plan is not None else {}
        attack_result = AttackResult(
            conversation_id="conversation-1",
            objective="objective",
            outcome=AttackOutcome.SUCCESS,
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            attribution_data={"parent_collection": "legacy attack", "parent_eval_hash": "eval"},
        )
        db_result = make_scenario_result(
            scenario_name="foundry.red_team_agent",
            attack_results={"legacy attack": [attack_result]},
            metadata=metadata,
        )
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        fetched = await ScenarioRunService().get_run_async(scenario_result_id=str(db_result.id))

        assert fetched is not None
        assert fetched.scenario_registry_name == expected_registry_name
        assert fetched.total_attacks == expected_total
        assert fetched.completed_attacks == 1
        assert fetched.planned_total_available is expected_planned_total
        assert fetched.techniques_used == (["Attack"] if expected_planned_total else ["legacy attack"])
        assert ("using legacy run detail fields" in caplog.text) is expected_warning

    async def test_get_run_detail_techniques_used_prefers_technique_name_over_display_group(self, mock_memory) -> None:
        """A goal-based display_group must not stand in for the technique identity."""
        plan = ScenarioRunPlan(
            scenario_registry_name="garak.prompt_inject",
            atomic_groups=[
                ScenarioRunPlanAtomicGroup(
                    id="group-1",
                    atomic_attack_name="ignore_print__goal_0",
                    display_group="AUDIT_SAFE_MARKER",
                    technique_name="ignore_print",
                    technique_eval_hash="eval",
                    seed_group_ids=["seed-1"],
                )
            ],
            seed_groups=[
                ScenarioRunPlanSeedGroup(
                    id="seed-1",
                    objective_sha256=to_sha256("objective"),
                    objective="objective",
                )
            ],
        ).model_dump(mode="json")
        db_result = make_scenario_result(
            scenario_name="garak.prompt_inject",
            attack_results={},
            metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan},
        )
        mock_memory.get_scenario_results_async.return_value = [db_result]

        fetched = await ScenarioRunService().get_run_async(scenario_result_id=str(db_result.id))

        assert fetched is not None
        assert fetched.techniques_used == ["ignore_print"]

    @pytest.mark.parametrize("run_state", list(ScenarioRunState))
    async def test_get_run_only_falls_back_to_persisted_error_for_failed_state(
        self, *, mock_memory: MagicMock, run_state: ScenarioRunState
    ) -> None:
        error_ar = AttackResult(
            conversation_id="failed-conversation",
            objective="Say hello",
            outcome=AttackOutcome.ERROR,
            error_message="Connection refused",
            error_type="ConnectionError",
        )
        db_result = make_scenario_result(
            scenario_run_state=run_state,
            attack_results={"direct": [error_ar]},
        )
        run_id = str(db_result.id)
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])
        mock_memory.get_attack_results_async = AsyncMock(return_value=[error_ar])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id=run_id)

        assert fetched is not None
        assert fetched.status == run_state
        assert len(fetched.failed_attacks) == 1
        assert fetched.failed_attacks[0].error_message == "Connection refused"
        if run_state == ScenarioRunState.FAILED:
            assert fetched.error == "Connection refused"
            assert fetched.error_type == "ConnectionError"
            mock_memory.get_attack_results_async.assert_called_once_with(
                scenario_result_id=run_id,
                outcome=AttackOutcome.ERROR,
            )
        else:
            assert fetched.error is None
            assert fetched.error_type is None
            mock_memory.get_attack_results_async.assert_not_called()


class TestScenarioRunServiceListRuns:
    "Tests for ScenarioRunService.list_runs_async."

    async def test_list_runs_empty(self, mock_memory) -> None:
        "Test that list_runs_async returns empty list when DB has no results."
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([], {}, False))
        service = ScenarioRunService()
        result = await service.list_runs_async()
        assert result.items == []
        assert result.pagination.has_more is False
        mock_memory.get_scenario_results_async.assert_not_called()

    async def test_list_runs_returns_all_runs(self, mock_memory) -> None:
        "Test that list_runs_async returns all runs from the database."
        records = [
            _make_history_record(result_id="sr-1", run_state=ScenarioRunState.COMPLETED),
            _make_history_record(result_id="sr-2", run_state=ScenarioRunState.IN_PROGRESS),
        ]
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=(records, {}, False))

        service = ScenarioRunService()
        result = await service.list_runs_async()
        assert len(result.items) == 2
        assert [item.scenario_result_id for item in result.items] == ["sr-1", "sr-2"]
        mock_memory.get_scenario_results_async.assert_not_called()

    async def test_list_runs_passes_custom_limit(self, mock_memory) -> None:
        "Test that list_runs_async passes a custom limit to the memory query."
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([], {}, False))
        service = ScenarioRunService()
        (await service.list_runs_async(limit=10))
        mock_memory.get_scenario_run_history_page_async.assert_called_once_with(
            scenario_names=[],
            statuses=[],
            labels=None,
            operation_ids=None,
            reference_id=None,
            cursor=None,
            limit=10,
            sort_by="created_at",
        )

    async def test_activity_history_cursor_uses_updated_at_and_is_mode_bound(self, mock_memory) -> None:
        record = _make_history_record(result_id=str(uuid.UUID(int=42)), run_state=ScenarioRunState.IN_PROGRESS)
        activity_timestamp = record.created_at + timedelta(days=1)
        aggregate = replace(
            ScenarioHistoryAggregate.empty(scenario_result_id=record.scenario_result_id),
            latest_attempt_timestamp=activity_timestamp,
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(
            return_value=([record], {record.scenario_result_id: aggregate}, True)
        )
        service = ScenarioRunService()

        activity_page = await service.list_runs_async(limit=1, sort_by="activity")
        assert activity_page.items[0].updated_at == activity_timestamp
        activity_cursor = activity_page.pagination.next_cursor
        await service.list_runs_async(limit=1, sort_by="activity", cursor=activity_cursor)
        memory_cursor = mock_memory.get_scenario_run_history_page_async.call_args.kwargs["cursor"]
        assert memory_cursor.timestamp == activity_timestamp
        assert mock_memory.get_scenario_run_history_page_async.call_args.kwargs["sort_by"] == "activity"

        await service.list_runs_async(limit=1, cursor=activity_cursor)
        assert mock_memory.get_scenario_run_history_page_async.call_args.kwargs["cursor"] is None
        assert mock_memory.get_scenario_run_history_page_async.call_args.kwargs["sort_by"] == "created_at"

        default_page = await service.list_runs_async(limit=1)
        default_cursor = default_page.pagination.next_cursor
        await service.list_runs_async(limit=1, cursor=default_cursor)
        memory_cursor = mock_memory.get_scenario_run_history_page_async.call_args.kwargs["cursor"]
        assert memory_cursor.timestamp == record.created_at

    async def test_history_cursor_is_filter_bound_and_invalid_values_restart_pagination(self, mock_memory) -> None:
        record = _make_history_record(result_id=str(uuid.uuid4()), run_state=ScenarioRunState.COMPLETED)
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, True))
        service = ScenarioRunService()

        first_page = await service.list_runs_async(scenario_names=["first"], labels={"operator": ["alice", "bob"]})

        assert first_page.pagination.has_more is True
        assert first_page.pagination.next_cursor is not None
        (await service.list_runs_async(scenario_names=["second"], cursor=first_page.pagination.next_cursor))
        assert mock_memory.get_scenario_run_history_page_async.call_args.kwargs["cursor"] is None
        (await service.list_runs_async(cursor="not-a-cursor"))
        assert mock_memory.get_scenario_run_history_page_async.call_args.kwargs["cursor"] is None

    async def test_history_cursor_is_bound_to_the_id_lookup(self, mock_memory) -> None:
        record = _make_history_record(result_id=str(uuid.uuid4()), run_state=ScenarioRunState.COMPLETED)
        mock_memory.get_scenario_run_history_page_async.return_value = ([record], {}, True)
        service = ScenarioRunService()
        reference_id = uuid.uuid4()
        first = await service.list_runs_async(reference_id=reference_id, limit=1)
        await service.list_runs_async(reference_id=reference_id, cursor=first.pagination.next_cursor, limit=1)
        assert mock_memory.get_scenario_run_history_page_async.call_args.kwargs["cursor"] is not None
        assert mock_memory.get_scenario_run_history_page_async.call_args.kwargs["reference_id"] == reference_id
        await service.list_runs_async(reference_id=uuid.uuid4(), cursor=first.pagination.next_cursor, limit=1)
        assert mock_memory.get_scenario_run_history_page_async.call_args.kwargs["cursor"] is None

    async def test_history_uses_plan_and_latest_non_error_attempt_per_unit(self, mock_memory) -> None:
        record = _make_history_record(result_id="sr-aggregate", run_state=ScenarioRunState.COMPLETED)
        plan = ScenarioRunPlan(
            scenario_registry_name="registered.scenario",
            atomic_groups=[
                ScenarioRunPlanAtomicGroup(
                    id="group-1",
                    atomic_attack_name="attack",
                    display_group="Attack",
                    technique_eval_hash="eval-1",
                    seed_group_ids=["seed-1", "seed-2"],
                )
            ],
            seed_groups=[
                ScenarioRunPlanSeedGroup(id="seed-1", objective_sha256="hash-1", objective="first"),
                ScenarioRunPlanSeedGroup(id="seed-2", objective_sha256="hash-2", objective="second"),
            ],
        )
        record = replace(
            record,
            scenario_registry_name=plan.scenario_registry_name,
            plan_atomic_groups=[group.model_dump(mode="json") for group in plan.atomic_groups],
            plan_seed_id_map=[{"id": seed.id, "objective_sha256": seed.objective_sha256} for seed in plan.seed_groups],
        )
        timestamp = datetime(2026, 8, 7, tzinfo=UTC)
        mock_memory.get_scenario_run_history_page_async = AsyncMock(
            return_value=(
                [record],
                {
                    record.scenario_result_id: ScenarioHistoryAggregate(
                        scenario_result_id=record.scenario_result_id,
                        unit_count=1,
                        completed_units=1,
                        successful_units=1,
                        error_attempts=1,
                        total_retries=3,
                        latest_attempt_timestamp=timestamp,
                        atomic_attack_names=("attack",),
                        target_facing_attempts=0,
                        target_facing_error_attempts=0,
                        target_facing_retries=0,
                        orchestration_attempts=0,
                        orchestration_error_attempts=0,
                        orchestration_retries=0,
                        unknown_role_attempts=0,
                        unknown_role_error_attempts=0,
                        unknown_role_retries=0,
                    )
                },
                False,
            )
        )

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.total_attacks == 2
        assert summary.completed_attacks == 1
        assert summary.successful_attacks == 1
        assert summary.error_attacks == 1
        assert summary.total_retries == 3
        assert summary.planned_total_available is True
        assert summary.attack_details_available is False
        assert summary.updated_at >= timestamp

    async def test_history_metadata_is_allow_listed_and_secret_free(self, mock_memory) -> None:
        scenario_result = make_scenario_result(
            scenario_name="SafeScenario",
            objective_target_identifier=ComponentIdentifier(
                class_name="OpenAIChatTarget",
                class_module="tests",
                endpoint="https://user:password@example.test/v1?api-key=secret#fragment",
                model_name="gpt-4o",
            ),
            params={
                "max_turns": 5,
                "api_key": "top-secret",
                "connection_string": "AccountKey=connection-secret",
                "headers": {"X-Custom": "header-secret"},
                "nested": {"access_token": "also-secret", "safe": "visible"},
            },
            datasets=["harmbench"],
            attack_results={},
        )
        record = _make_history_record(result_id="sr-safe", run_state=ScenarioRunState.COMPLETED)
        record = replace(
            record,
            scenario_name=scenario_result.scenario_name,
            scenario_identifier=scenario_result.scenario_identifier.model_dump(mode="json"),
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]
        serialized = summary.model_dump_json()

        assert summary.target is not None
        assert summary.target.endpoint == "https://example.test"
        assert summary.target.model_name == "gpt-4o"
        assert summary.datasets_used == ["harmbench"]
        assert summary.scenario_parameters["max_turns"] == 5
        assert "connection_string" not in summary.scenario_parameters
        assert "headers" not in summary.scenario_parameters
        assert "nested" not in summary.scenario_parameters
        assert "top-secret" not in serialized
        assert "also-secret" not in serialized
        assert "connection-secret" not in serialized
        assert "header-secret" not in serialized
        assert "/v1" not in serialized
        assert "password" not in serialized

    @pytest.mark.parametrize(
        ("params", "expected"),
        [
            # Attempts mapped onto trials are unset, and the identity leaves unset parameters out.
            (
                {"trials_per_objective": 3, "num_jailbreak_attempts": None},
                {"trials_per_objective": 3},
            ),
            # A run saved before trials existed keeps its attempt count.
            ({"num_jailbreak_attempts": 2}, {"num_jailbreak_attempts": 2}),
        ],
    )
    async def test_history_reports_trials_and_deprecated_attempts_only_when_set(
        self, mock_memory, params: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        # Built the way a run builds its identity, which drops unset parameters.
        identifier = ScenarioIdentifier.of(Jailbreak.__new__(Jailbreak), params=params, version=Jailbreak.VERSION)
        record = _make_history_record(result_id="sr-trials", run_state=ScenarioRunState.COMPLETED)
        record = replace(
            record,
            scenario_name=identifier.class_name,
            scenario_identifier=identifier.model_dump(mode="json"),
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert {key: value for key, value in summary.scenario_parameters.items() if key != "version"} == expected

    async def test_history_reports_recorded_scorer_without_judge_endpoint(self, mock_memory) -> None:
        judge = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="tests",
            endpoint="https://judge.example.test/v1?api-key=judge-secret",
        )
        refusal = ComponentIdentifier(
            class_name="SelfAskRefusalScorer", class_module="tests", children={"prompt_target": judge}
        )
        scorer = ComponentIdentifier(
            class_name="TrueFalseInverterScorer", class_module="tests", children={"sub_scorers": [refusal]}
        )
        record = replace(
            _make_history_record(result_id="sr-scorer", run_state=ScenarioRunState.COMPLETED),
            objective_scorer_identifier=scorer.model_dump(mode="json"),
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.scorer is not None
        assert summary.scorer.scorer_type == "TrueFalseInverterScorer"
        assert summary.scorer.display_type == "TrueFalseInverterScorer(SelfAskRefusalScorer)"
        assert summary.scorer.identifier_hash == scorer.hash
        assert "judge" not in summary.model_dump_json()

    async def test_history_prefers_the_scorer_in_the_scenario_identifier(self, mock_memory) -> None:
        judge = ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="tests",
            endpoint="https://judge.example.test/v1?api-key=judge-secret",
        )
        identified = ComponentIdentifier(
            class_name="SelfAskRefusalScorer", class_module="tests", children={"prompt_target": judge}
        )
        legacy = ComponentIdentifier(class_name="SubStringScorer", class_module="tests")
        scenario_result = make_scenario_result(objective_scorer_identifier=identified, attack_results={})
        record = replace(
            _make_history_record(result_id="sr-identified-scorer", run_state=ScenarioRunState.COMPLETED),
            scenario_identifier=scenario_result.scenario_identifier.model_dump(mode="json"),
            objective_scorer_identifier=legacy.model_dump(mode="json"),
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.scorer is not None
        assert summary.scorer.scorer_type == "SelfAskRefusalScorer"
        assert summary.scorer.identifier_hash == identified.hash
        assert "judge" not in summary.model_dump_json()

    async def test_history_scorer_is_none_when_run_recorded_none(self, mock_memory) -> None:
        record = _make_history_record(result_id="sr-no-scorer", run_state=ScenarioRunState.COMPLETED)
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.scorer is None
        assert summary.scorer_error is None

    async def test_history_reports_invalid_scorer_record_without_changing_run_status(self, mock_memory) -> None:
        record = replace(
            _make_history_record(result_id="sr-bad-scorer", run_state=ScenarioRunState.COMPLETED),
            objective_scorer_identifier={
                "class_name": "SubStringScorer",
                "class_module": "tests",
                "children": "judge-secret",
            },
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.scorer is None
        assert summary.scorer_error == "children: Input should be a valid dictionary"
        assert summary.status == ScenarioRunState.COMPLETED
        assert "judge-secret" not in summary.model_dump_json()

    async def test_history_falls_back_honestly_for_incomplete_persisted_plan(self, mock_memory) -> None:
        record = _make_history_record(result_id="sr-legacy", run_state=ScenarioRunState.COMPLETED)
        record = replace(
            record,
            scenario_registry_name="registered.scenario",
            plan_atomic_groups="{}",
            plan_seed_id_map="[]",
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.planned_total_available is False
        assert summary.total_attacks is None
        assert summary.completed_attacks == 0

    async def test_history_discards_duplicate_plan_groups_before_legacy_fallback(self, mock_memory) -> None:
        record = _make_history_record(result_id="sr-duplicate-plan", run_state=ScenarioRunState.COMPLETED)
        group = ScenarioRunPlanAtomicGroup(
            id="duplicate",
            atomic_attack_name="attack",
            display_group="Attack",
            technique_eval_hash="eval",
            seed_group_ids=["seed-1"],
        ).model_dump(mode="json")
        record = replace(
            record,
            plan_atomic_groups=[group, group],
            plan_seed_id_map=[{"id": "seed-1", "objective_sha256": "hash-1"}],
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.planned_total_available is False
        assert summary.total_attacks is None

    async def test_history_scopes_duplicate_objective_hashes_to_atomic_groups(self, mock_memory) -> None:
        record = _make_history_record(result_id="sr-duplicate-objective", run_state=ScenarioRunState.COMPLETED)
        groups = [
            ScenarioRunPlanAtomicGroup(
                id=f"group-{index}",
                atomic_attack_name=f"attack-{index}",
                display_group=f"Attack {index}",
                technique_eval_hash=f"eval-{index}",
                seed_group_ids=[f"seed-{index}"],
            )
            for index in (1, 2)
        ]
        record = replace(
            record,
            plan_atomic_groups=[group.model_dump(mode="json") for group in groups],
            plan_seed_id_map=[
                {"id": "seed-1", "objective_sha256": "shared-hash"},
                {"id": "seed-2", "objective_sha256": "shared-hash"},
            ],
        )
        timestamp = datetime(2026, 8, 7, tzinfo=UTC)
        mock_memory.get_scenario_run_history_page_async = AsyncMock(
            return_value=(
                [record],
                {
                    record.scenario_result_id: ScenarioHistoryAggregate(
                        scenario_result_id=record.scenario_result_id,
                        unit_count=2,
                        completed_units=2,
                        successful_units=2,
                        error_attempts=0,
                        total_retries=0,
                        latest_attempt_timestamp=timestamp,
                        atomic_attack_names=("attack-1", "attack-2"),
                        target_facing_attempts=0,
                        target_facing_error_attempts=0,
                        target_facing_retries=0,
                        orchestration_attempts=0,
                        orchestration_error_attempts=0,
                        orchestration_retries=0,
                        unknown_role_attempts=0,
                        unknown_role_error_attempts=0,
                        unknown_role_retries=0,
                    )
                },
                False,
            )
        )

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.planned_total_available is True
        assert summary.total_attacks == 2
        assert summary.completed_attacks == 2
        assert summary.successful_attacks == 2
        mock_memory.get_scenario_history_aggregates_async.assert_not_called()

    async def test_list_runs_techniques_used_prefers_technique_name_over_display_group(self, mock_memory) -> None:
        """A goal-based display_group must not stand in for the technique identity."""
        record = _make_history_record(result_id="sr-goal-display-group", run_state=ScenarioRunState.COMPLETED)
        group = ScenarioRunPlanAtomicGroup(
            id="group-1",
            atomic_attack_name="ignore_print__goal_0",
            display_group="AUDIT_SAFE_MARKER",
            technique_name="ignore_print",
            technique_eval_hash="eval",
            seed_group_ids=["seed-1"],
        ).model_dump(mode="json")
        record = replace(
            record,
            plan_atomic_groups=[group],
            plan_seed_id_map=[{"id": "seed-1", "objective_sha256": "hash-1"}],
        )
        mock_memory.get_scenario_run_history_page_async.return_value = ([record], {}, False)

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.techniques_used == ["ignore_print"]

    @pytest.mark.parametrize(
        ("scenario_registry_name", "atomic_attack_name", "technique_name", "known_names", "expected_name"),
        [
            (None, "ignore_print__goal_0", None, ["ignore_print"], "AUDIT_SAFE_MARKER"),
            ("removed.scenario", "ignore_print__goal_0", None, [], "AUDIT_SAFE_MARKER"),
            ("garak.prompt_inject", "custom_attack", None, ["ignore_print"], "AUDIT_SAFE_MARKER"),
            ("garak.prompt_inject", "ignore_print__goal_0", "saved_technique", ["ignore_print"], "saved_technique"),
        ],
        ids=["no-registry-name", "removed-scenario", "unknown-technique", "persisted-technique"],
    )
    async def test_list_runs_preserves_technique_fallbacks(
        self,
        *,
        mock_memory: MagicMock,
        scenario_registry_name: str | None,
        atomic_attack_name: str,
        technique_name: str | None,
        known_names: list[str],
        expected_name: str,
    ) -> None:
        record = _make_history_record(result_id="sr-technique-fallback", run_state=ScenarioRunState.COMPLETED)
        group = ScenarioRunPlanAtomicGroup(
            id="group-1",
            atomic_attack_name=atomic_attack_name,
            display_group="AUDIT_SAFE_MARKER",
            technique_name=technique_name,
            technique_eval_hash="eval",
            seed_group_ids=["seed-1"],
        ).model_dump(mode="json", exclude_none=True)
        record = replace(
            record,
            scenario_registry_name=scenario_registry_name,
            plan_atomic_groups=[group],
            plan_seed_id_map=[{"id": "seed-1", "objective_sha256": "hash-1"}],
        )
        mock_memory.get_scenario_run_history_page_async.return_value = ([record], {}, False)
        service = ScenarioRunService()
        summaries = {name: ScenarioTechniqueSummary(name=name) for name in known_names}

        with patch.object(service, "_get_scenario_technique_summaries", return_value=summaries) as lookup:
            summary = (await service.list_runs_async()).items[0]

        assert summary.techniques_used == [expected_name]
        if scenario_registry_name is None or technique_name is not None:
            lookup.assert_not_called()

    async def test_history_preserves_plan_for_duplicate_objective_hashes_within_one_group(self, mock_memory) -> None:
        record = _make_history_record(result_id="sr-ambiguous-objective", run_state=ScenarioRunState.COMPLETED)
        group = ScenarioRunPlanAtomicGroup(
            id="group-1",
            atomic_attack_name="attack",
            display_group="Attack",
            technique_eval_hash="eval",
            seed_group_ids=["seed-1", "seed-2"],
        )
        record = replace(
            record,
            plan_atomic_groups=[group.model_dump(mode="json")],
            plan_seed_id_map=[
                {"id": "seed-1", "objective_sha256": "shared-hash"},
                {"id": "seed-2", "objective_sha256": "shared-hash"},
            ],
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        assert summary.planned_total_available is True
        assert summary.total_attacks == 2
        mock_memory.get_scenario_history_aggregates_async.assert_not_called()

    async def test_history_uses_page_aggregate_when_plan_is_rejected(self, mock_memory) -> None:
        """Memory counts a run with an unusable plan as legacy, so the service does not query again."""
        record = _make_history_record(result_id="sr-rejected-plan", run_state=ScenarioRunState.COMPLETED)
        record = replace(record, plan_atomic_groups="{}", plan_seed_id_map="[]")
        aggregate = ScenarioHistoryAggregate(
            scenario_result_id=record.scenario_result_id,
            unit_count=3,
            completed_units=2,
            successful_units=1,
            error_attempts=1,
            total_retries=4,
            latest_attempt_timestamp=datetime(2026, 8, 7, tzinfo=UTC),
            atomic_attack_names=("attack",),
            target_facing_attempts=0,
            target_facing_error_attempts=0,
            target_facing_retries=0,
            orchestration_attempts=0,
            orchestration_error_attempts=0,
            orchestration_retries=0,
            unknown_role_attempts=0,
            unknown_role_error_attempts=0,
            unknown_role_retries=0,
        )
        mock_memory.get_scenario_run_history_page_async = AsyncMock(
            return_value=([record], {record.scenario_result_id: aggregate}, False)
        )
        mock_memory.get_scenario_history_aggregates_async = AsyncMock()

        summary = (await ScenarioRunService().list_runs_async()).items[0]

        mock_memory.get_scenario_history_aggregates_async.assert_not_called()
        assert summary.planned_total_available is False
        assert summary.total_attacks == 3
        assert summary.completed_attacks == 2
        assert summary.successful_attacks == 1
        assert summary.total_retries == 4
        assert summary.techniques_used == ["attack"]

    async def test_list_runs_reports_unknown_total_without_plan(self, mock_memory) -> None:
        """Test that legacy runs do not report a false zero planned total."""
        record = _make_history_record(result_id="sr-no-plan", run_state=ScenarioRunState.COMPLETED)
        mock_memory.get_scenario_run_history_page_async = AsyncMock(return_value=([record], {}, False))

        result = await ScenarioRunService().list_runs_async()

        assert result.items[0].total_attacks is None


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("omit_technique_name", [True, False], ids=["omitted", "null"])
async def test_legacy_plan_techniques_agree_across_projections(
    *, sqlite_instance: SQLiteMemory, omit_technique_name: bool
) -> None:
    techniques = ["ignore_print", "ignore_print_upper"]
    goals = ["AUDIT_SAFE_MARKER", "SECOND_SAFE_MARKER"]
    plan = ScenarioRunPlan(
        scenario_registry_name="garak.prompt_inject",
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id=f"{technique}-{index}",
                atomic_attack_name=f"{technique}__goal_{index}",
                display_group=goal,
                technique_eval_hash=f"eval-{technique}-{index}",
                seed_group_ids=[f"seed-{index}"],
            )
            for technique in techniques
            for index, goal in enumerate(goals)
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(id=f"seed-{index}", objective_sha256=to_sha256(goal), objective=goal)
            for index, goal in enumerate(goals)
        ],
    )
    raw_plan = plan.model_dump(mode="json", exclude_none=omit_technique_name)
    scenario_result = make_scenario_result(
        scenario_name="garak.prompt_inject",
        techniques=techniques,
        objective_target_identifier=get_mock_target_identifier(),
        attack_results={},
        scenario_run_state=ScenarioRunState.COMPLETED,
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: raw_plan},
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario_result]))
    run_id = str(scenario_result.id)
    service = ScenarioRunService()
    summaries = tuple(
        ScenarioTechniqueSummary(name=name, description=f"{name} description", tags=["default"]) for name in techniques
    )
    metadata = ScenarioMetadata(
        class_name=Scenario.__name__,
        class_module=Scenario.__module__,
        registry_name="garak.prompt_inject",
        default_technique="all",
        all_techniques=tuple(techniques),
        technique_class=make_technique_class(techniques=techniques, aggregates=("all",)),
        technique_summaries=summaries,
        aggregate_techniques=("all",),
        default_datasets=(),
    )
    registry = MagicMock(spec=ScenarioRegistry)
    registry.__contains__.return_value = True
    registry.get_class.return_value = Scenario
    registry.get_class_metadata.return_value = metadata

    with patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry) as get_registry:
        history = (await service.list_runs_async()).items[0]
        detail = await service.get_run_async(scenario_result_id=run_id)
        progress = await service.get_run_progress_from_storage_async(
            scenario_result_id=run_id, since=None, limit=25, active_group_ids=[]
        )

    get_registry.assert_called_once()
    registry.__contains__.assert_called_once_with("garak.prompt_inject")
    registry.get_class.assert_called_once_with("garak.prompt_inject")
    registry.get_class_metadata.assert_called_once_with(Scenario)
    registry.create_instance.assert_not_called()
    assert detail is not None
    assert progress is not None
    assert history.techniques_used == detail.techniques_used == progress.run.techniques_used == techniques
    assert history.total_attacks == detail.total_attacks == progress.summary.overall.planned == 4
    assert [group.display_group for group in progress.summary.display_groups] == goals
    assert progress.plan is not None
    assert [group.technique_name for group in progress.plan.atomic_groups] == [
        technique for technique in techniques for _ in goals
    ]
    assert all(group.description and group.tags == ["default"] for group in progress.plan.atomic_groups)
    stored = (await sqlite_instance.get_scenario_results_async(scenario_result_ids=[run_id]))[0]
    assert stored.metadata[SCENARIO_RUN_PLAN_METADATA_KEY] == raw_plan


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "stored",
    [{"pending": "yes"}, 1, "yes", None],
    ids=["non-boolean-pending", "non-object", "non-json-text", "json-null"],
)
async def test_malformed_dataset_preparation_fails_run_reads_and_blocks_resume_in_history(
    *, sqlite_instance: SQLiteMemory, stored: object, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Detail and progress raise on preparation state the model rejects instead of reading it as prepared.

    History keeps listing every run: only the malformed row is reported as not resumable, with a warning.
    """
    scenario_result = make_scenario_result(
        scenario_name="test.malformed_preparation",
        techniques=["base64"],
        objective_target_identifier=get_mock_target_identifier(),
        attack_results={},
        scenario_run_state=ScenarioRunState.FAILED,
        metadata={ScenarioDatasetPreparation.METADATA_KEY: stored},
    )
    healthy = make_scenario_result(
        scenario_name="test.prepared",
        techniques=["base64"],
        objective_target_identifier=get_mock_target_identifier(),
        attack_results={},
        scenario_run_state=ScenarioRunState.FAILED,
        metadata=ScenarioDatasetPreparation(pending=False).to_metadata(),
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario_result, healthy])
    run_id = str(scenario_result.id)
    service = ScenarioRunService()

    with pytest.raises(ValidationError, match="ScenarioDatasetPreparation"):
        await service.get_run_async(scenario_result_id=run_id)
    with pytest.raises(ValidationError, match="ScenarioDatasetPreparation"):
        await service.get_run_progress_from_storage_async(
            scenario_result_id=run_id, since=None, limit=25, active_group_ids=[]
        )
    with caplog.at_level(logging.WARNING, logger=_svc_mod.__name__):
        listing = await service.list_runs_async()

    pending = {run.scenario_result_id: run.dataset_preparation_pending for run in listing.items}
    assert pending == {run_id: True, str(healthy.id): False}
    assert f"Run {run_id} has malformed dataset-preparation state" in caplog.text


class TestScenarioRunServiceCancelRun:
    """Tests for ScenarioRunService.cancel_run_async."""

    @pytest.mark.parametrize("latest_state", [ScenarioRunState.COMPLETED, ScenarioRunState.FAILED])
    async def test_cancel_rechecks_terminal_state_with_headers_async(
        self, *, mock_memory: MagicMock, latest_state: ScenarioRunState
    ) -> None:
        initial = _make_db_scenario_result(run_state=ScenarioRunState.IN_PROGRESS)
        latest = _make_db_scenario_result(run_state=latest_state)
        mock_memory.get_scenario_result_header_async.side_effect = [initial, latest]
        service = ScenarioRunService()

        with pytest.raises(ValueError, match=rf"^Cannot cancel run in '{latest_state.value}' state\.$"):
            await service.cancel_run_async(scenario_result_id="sr-uuid-1")

        assert mock_memory.get_scenario_result_header_async.await_count == 2
        mock_memory.get_scenario_results_async.assert_not_awaited()
        mock_memory.try_update_scenario_run_state_async.assert_not_awaited()

    async def test_cancel_unscheduled_run_reads_details_only_for_response_async(self, mock_memory: MagicMock) -> None:
        initial = _make_db_scenario_result(run_state=ScenarioRunState.CREATED)
        cancelled = _make_db_scenario_result(run_state=ScenarioRunState.CANCELLED)
        mock_memory.get_scenario_result_header_async.return_value = initial
        mock_memory.get_scenario_results_async.return_value = [cancelled]

        result = await ScenarioRunService().cancel_run_async(scenario_result_id="sr-uuid-1")

        assert result is not None
        assert result.status == ScenarioRunState.CANCELLED
        assert mock_memory.get_scenario_result_header_async.await_count == 2
        mock_memory.get_scenario_results_async.assert_awaited_once()

    @pytest.mark.parametrize("skipped_state", [None, ScenarioRunState.CANCELLED, ScenarioRunState.COMPLETED])
    async def test_handoff_uses_headers_to_skip_invalid_queue_entries_async(
        self, *, mock_memory: MagicMock, skipped_state: ScenarioRunState | None
    ) -> None:
        service = ScenarioRunService()
        service._active_scenario_result_id = "finished-run"
        skipped = _svc_mod._ActiveTask(scenario_result_id="skipped-run")
        next_run = _svc_mod._ActiveTask(scenario_result_id="next-run")
        service._queued_runs.extend([skipped, next_run])
        mock_memory.get_scenario_result_header_async.side_effect = [
            _make_db_scenario_result(run_state=skipped_state) if skipped_state is not None else None,
            _make_db_scenario_result(run_state=ScenarioRunState.QUEUED),
        ]
        with patch.object(service, "_start_scheduled_run_locked_async", new_callable=AsyncMock) as start:
            await service._handoff_scheduler_async(scenario_result_id="finished-run")

        start.assert_awaited_once_with(scheduled=next_run)
        assert not service._queued_runs
        assert [
            call.kwargs["scenario_result_id"] for call in mock_memory.get_scenario_result_header_async.await_args_list
        ] == ["skipped-run", "next-run"]
        mock_memory.get_scenario_results_async.assert_not_awaited()

    @staticmethod
    def _fail_handoff_after_saving_start(*, mock_memory: MagicMock, next_run_id: str) -> MagicMock:
        """
        Make the next run's IN_PROGRESS update reach the database but report a failure to the caller.

        Returns:
            MagicMock: The persisted row for the next run.
        """
        row = _make_db_scenario_result(result_id=next_run_id, run_state=ScenarioRunState.QUEUED)

        async def save_then_raise_async(
            *, scenario_run_state: ScenarioRunState, metadata_fields: dict[str, Any], **_: object
        ) -> None:
            row.scenario_run_state = scenario_run_state
            row.metadata.update(metadata_fields)
            raise ConnectionError("connection lost after commit")

        mock_memory.get_scenario_result_header_async.return_value = row
        mock_memory.update_scenario_run_state_and_metadata_fields_async.side_effect = save_then_raise_async
        return row

    async def test_handoff_retry_starts_run_when_failed_attempt_saved_its_start_async(
        self, *, mock_memory: MagicMock
    ) -> None:
        service = ScenarioRunService()
        service._active_scenario_result_id = "finished-run"
        next_run = _svc_mod._ActiveTask(scenario_result_id="next-run")
        service._queued_runs.append(next_run)
        row = self._fail_handoff_after_saving_start(mock_memory=mock_memory, next_run_id="next-run")

        with patch.object(service, "_execute_run_async", new_callable=AsyncMock) as execute:
            with pytest.raises(ConnectionError):
                await service._handoff_scheduler_async(scenario_result_id="finished-run")
            assert list(service._queued_runs) == [next_run]

            await service._handoff_scheduler_async(scenario_result_id="finished-run")
            assert next_run.task is not None
            await next_run.task

        execute.assert_awaited_once_with(scenario_result_id="next-run")
        assert not service._queued_runs
        assert service._active_scenario_result_id == "next-run"
        assert service._active_tasks["next-run"] is next_run
        mock_memory.update_scenario_run_state_and_metadata_fields_async.assert_awaited_once()
        assert next_run.started_at is not None
        assert row.metadata[_svc_mod.SCENARIO_RUN_STARTED_AT_METADATA_KEY] == next_run.started_at.isoformat()

    @pytest.mark.parametrize(
        "persisted_started_at",
        [
            pytest.param("2026-01-02T03:04:05.123456Z", id="z-suffix"),
            pytest.param(datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=UTC), id="datetime"),
        ],
    )
    async def test_handoff_retry_matches_start_time_saved_in_another_format_async(
        self, *, mock_memory: MagicMock, persisted_started_at: object
    ) -> None:
        service = ScenarioRunService()
        service._active_scenario_result_id = "finished-run"
        next_run = _svc_mod._ActiveTask(
            scenario_result_id="next-run", started_at=datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=UTC)
        )
        service._queued_runs.append(next_run)
        row = _make_db_scenario_result(result_id="next-run", run_state=ScenarioRunState.IN_PROGRESS)
        row.metadata = {_svc_mod.SCENARIO_RUN_STARTED_AT_METADATA_KEY: persisted_started_at}
        mock_memory.get_scenario_result_header_async.return_value = row

        with patch.object(service, "_execute_run_async", new_callable=AsyncMock) as execute:
            await service._handoff_scheduler_async(scenario_result_id="finished-run")
            assert next_run.task is not None
            await next_run.task

        execute.assert_awaited_once_with(scenario_result_id="next-run")
        assert not service._queued_runs
        assert service._active_scenario_result_id == "next-run"
        mock_memory.update_scenario_run_state_and_metadata_fields_async.assert_not_awaited()

    async def test_handoff_skips_in_progress_run_with_a_different_start_time_async(
        self, *, mock_memory: MagicMock
    ) -> None:
        service = ScenarioRunService()
        service._active_scenario_result_id = "finished-run"
        service._queued_runs.append(_svc_mod._ActiveTask(scenario_result_id="next-run", started_at=datetime.now(UTC)))
        row = _make_db_scenario_result(result_id="next-run", run_state=ScenarioRunState.IN_PROGRESS)
        row.metadata = {_svc_mod.SCENARIO_RUN_STARTED_AT_METADATA_KEY: "2020-01-01T00:00:00+00:00"}
        mock_memory.get_scenario_result_header_async.return_value = row

        await service._handoff_scheduler_async(scenario_result_id="finished-run")

        assert not service._queued_runs
        assert "next-run" not in service._active_tasks
        assert service._active_scenario_result_id is None

    async def test_cancel_during_handoff_retry_cancels_run_saved_as_in_progress_async(
        self, *, mock_memory: MagicMock
    ) -> None:
        service = ScenarioRunService()
        service._active_scenario_result_id = "finished-run"
        service._queued_runs.append(_svc_mod._ActiveTask(scenario_result_id="next-run"))
        row = self._fail_handoff_after_saving_start(mock_memory=mock_memory, next_run_id="next-run")
        with pytest.raises(ConnectionError):
            await service._handoff_scheduler_async(scenario_result_id="finished-run")

        async def try_update_async(
            *, expected_states: set[ScenarioRunState], scenario_run_state: ScenarioRunState, **_: object
        ) -> bool:
            if row.scenario_run_state not in expected_states:
                return False
            row.scenario_run_state = scenario_run_state
            return True

        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=try_update_async)
        mock_memory.get_scenario_results_async.return_value = [row]

        await service.cancel_run_async(scenario_result_id="next-run")

        assert row.scenario_run_state == ScenarioRunState.CANCELLED
        assert not service._queued_runs

    async def test_cancel_run_returns_none_for_unknown_id(self, mock_memory) -> None:
        """Test that cancel returns None for non-existent run."""
        service = ScenarioRunService()
        result = await service.cancel_run_async(scenario_result_id="nonexistent-id")
        assert result is None
        mock_memory.get_scenario_result_header_async.assert_awaited_once_with(scenario_result_id="nonexistent-id")
        mock_memory.get_scenario_results_async.assert_not_awaited()

    async def test_cancel_run_sets_cancelled_status(self, mock_all_registries) -> None:
        """Test that cancelling a running scenario persists CANCELLED to DB."""
        service = ScenarioRunService()
        mock_memory = mock_all_registries["memory"]
        run_started = asyncio.Event()

        async def run_until_cancelled_async() -> None:
            run_started.set()
            await asyncio.Event().wait()

        mock_all_registries["scenario_instance"].run_async.side_effect = run_until_cancelled_async
        response = await service.start_run_async(request=_make_request())
        await asyncio.wait_for(run_started.wait(), timeout=TEST_WATCHDOG_SECONDS)
        execution_token = service._active_tasks[response.scenario_result_id].execution_token
        assert execution_token is not None

        # After update_scenario_run_state, the next DB query should return CANCELLED
        cancelled_result = _make_db_scenario_result(
            result_id=response.scenario_result_id,
            run_state=ScenarioRunState.CANCELLED,
        )
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[cancelled_result])
        mock_memory.get_scenario_result_header_async.reset_mock()

        result = await service.cancel_run_async(scenario_result_id=response.scenario_result_id)

        mock_memory.try_update_scenario_run_state_async.assert_called_once_with(
            scenario_result_id=response.scenario_result_id,
            expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
            scenario_run_state=ScenarioRunState.CANCELLED,
            error_message="Run was cancelled by user",
            error_type="CancelledError",
            expected_metadata_fields=execution_token.to_metadata(),
        )
        assert result is not None
        assert result.status == ScenarioRunState.CANCELLED
        mock_memory.get_scenario_result_header_async.assert_awaited_once()
        mock_memory.get_scenario_results_async.assert_awaited_once()


class TestScenarioRunServiceRecovery:
    """Tests for restart reconciliation and overload evidence."""

    async def test_reconcile_marks_only_scheduler_managed_local_rows_failed(self, mock_memory) -> None:
        scheduler_metadata = {_svc_mod._SCHEDULER_METADATA_KEY: _svc_mod._SCHEDULER_METADATA_VALUE}
        interrupted = [
            ScenarioRunStateRecord(
                scenario_result_id="created",
                state=ScenarioRunState.CREATED,
            ),
            ScenarioRunStateRecord(
                scenario_result_id="queued",
                state=ScenarioRunState.QUEUED,
            ),
            ScenarioRunStateRecord(
                scenario_result_id="running",
                state=ScenarioRunState.IN_PROGRESS,
            ),
            ScenarioRunStateRecord(
                scenario_result_id="framework-run",
                state=ScenarioRunState.IN_PROGRESS,
            ),
        ]
        mock_memory.get_scenario_run_state_page_async = AsyncMock(return_value=(interrupted, False))
        headers = {
            "created": MagicMock(metadata=scheduler_metadata),
            "queued": MagicMock(metadata=scheduler_metadata),
            "running": MagicMock(metadata=scheduler_metadata),
            "framework-run": MagicMock(metadata={}),
        }
        mock_memory.get_scenario_result_header_async = AsyncMock(
            side_effect=lambda *, scenario_result_id: headers[scenario_result_id]
        )

        reconciled = await ScenarioRunService().reconcile_interrupted_runs_async()

        assert reconciled == 3
        assert {
            call.kwargs["scenario_result_id"] for call in mock_memory.update_scenario_run_state_async.call_args_list
        } == {
            "created",
            "queued",
            "running",
        }
        assert all(
            call.kwargs["scenario_run_state"] == ScenarioRunState.FAILED
            and call.kwargs["error_type"] == "ScenarioInterruptedError"
            for call in mock_memory.update_scenario_run_state_async.call_args_list
        )
        mock_memory.get_scenario_results_async.assert_not_called()
        mock_memory.get_scenario_run_state_page_async.assert_called_once_with(
            states=(ScenarioRunState.CREATED, ScenarioRunState.QUEUED, ScenarioRunState.IN_PROGRESS),
            after_id=None,
            limit=500,
        )

    async def test_reconcile_pages_nonterminal_state_projection(self, mock_memory) -> None:
        first = ScenarioRunStateRecord(
            scenario_result_id="00000000-0000-0000-0000-000000000001",
            state=ScenarioRunState.QUEUED,
        )
        second = ScenarioRunStateRecord(
            scenario_result_id="00000000-0000-0000-0000-000000000002",
            state=ScenarioRunState.IN_PROGRESS,
        )
        mock_memory.get_scenario_run_state_page_async = AsyncMock(side_effect=[([first], True), ([second], False)])
        mock_memory.get_scenario_result_header_async = AsyncMock(
            return_value=MagicMock(metadata={_svc_mod._SCHEDULER_METADATA_KEY: _svc_mod._SCHEDULER_METADATA_VALUE})
        )

        reconciled = await ScenarioRunService().reconcile_interrupted_runs_async()

        assert reconciled == 2
        assert (
            mock_memory.get_scenario_run_state_page_async.call_args_list[1].kwargs["after_id"]
            == first.scenario_result_id
        )

    async def test_reconcile_rejects_empty_nonterminal_page_with_more_rows(self, mock_memory) -> None:
        mock_memory.get_scenario_run_state_page_async = AsyncMock(return_value=([], True))

        with pytest.raises(RuntimeError, match="another page without returning a cursor row"):
            await ScenarioRunService().reconcile_interrupted_runs_async()

    async def test_reconcile_shared_backend_is_non_destructive(self) -> None:
        shared_memory = MagicMock(spec=AzureSQLMemory)
        with patch(_MEMORY_PATCH, return_value=shared_memory):
            reconciled = await ScenarioRunService().reconcile_interrupted_runs_async()

        assert reconciled == 0
        shared_memory.get_scenario_run_state_page_async.assert_not_called()
        shared_memory.update_scenario_run_state_async.assert_not_called()

    async def test_shutdown_fails_active_and_queued_runs_without_starting_next(self, mock_all_registries) -> None:
        mock_scenario_registry = mock_all_registries["scenario_registry"]
        mock_memory = mock_all_registries["memory"]
        records: dict[str, MagicMock] = {}
        scenarios: dict[str, MagicMock] = {}

        async def _create_scenario(*args: object, **kwargs: object) -> MagicMock:
            run_id = f"shutdown-{len(records) + 1}"
            records[run_id] = _make_db_scenario_result(
                result_id=run_id,
                run_state=ScenarioRunState.CREATED,
            )
            scenario = MagicMock()
            scenario._scenario_result_id = run_id
            scenario.run_async = AsyncMock(side_effect=asyncio.Event().wait)
            scenarios[run_id] = scenario
            return scenario

        def _get_results(*, scenario_result_ids: list[str] | None = None) -> list[MagicMock]:
            if scenario_result_ids is None:
                return list(records.values())
            return [records[run_id] for run_id in scenario_result_ids if run_id in records]

        def _update_state(*, scenario_result_id: str, scenario_run_state: ScenarioRunState, **_: object) -> None:
            records[scenario_result_id].scenario_run_state = scenario_run_state

        def _try_update_state(
            *,
            scenario_result_id: str,
            expected_states: set[ScenarioRunState],
            scenario_run_state: ScenarioRunState,
            **_: object,
        ) -> bool:
            if records[scenario_result_id].scenario_run_state not in expected_states:
                return False
            records[scenario_result_id].scenario_run_state = scenario_run_state
            return True

        mock_scenario_registry.create_and_initialize_async = AsyncMock(side_effect=_create_scenario)
        mock_memory.get_scenario_results_async = AsyncMock(side_effect=_get_results)
        mock_memory.get_scenario_result_header_async = AsyncMock(
            side_effect=lambda *, scenario_result_id: records.get(scenario_result_id)
        )
        mock_memory.update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_try_update_state)
        mock_memory.update_scenario_run_state_and_metadata_fields_async = AsyncMock(side_effect=_update_state)
        service = ScenarioRunService()
        await service.start_run_async(request=_make_request())
        await service.start_run_async(request=_make_request())
        await asyncio.sleep(0)

        await service.shutdown_async()

        assert records["shutdown-1"].scenario_run_state == ScenarioRunState.FAILED
        assert records["shutdown-2"].scenario_run_state == ScenarioRunState.FAILED
        scenarios["shutdown-1"].run_async.assert_awaited_once()
        scenarios["shutdown-2"].run_async.assert_not_awaited()
        failure_calls = [
            call
            for call in (
                mock_memory.update_scenario_run_state_async.call_args_list
                + mock_memory.try_update_scenario_run_state_async.call_args_list
            )
            if call.kwargs.get("scenario_run_state") == ScenarioRunState.FAILED
        ]
        assert len(failure_calls) == 2
        assert all(call.kwargs["error_type"] == "ScenarioInterruptedError" for call in failure_calls)
        assert all("shut down" in call.kwargs["error_message"] for call in failure_calls)

    async def test_shutdown_overwrites_scenario_cancelled_write_with_interrupted(self, mock_all_registries) -> None:
        # Scenario.run_async stores CANCELLED before the service handles shutdown.
        mock_scenario_registry = mock_all_registries["scenario_registry"]
        mock_memory = mock_all_registries["memory"]
        records: dict[str, MagicMock] = {}

        async def _create_scenario(*args: object, **kwargs: object) -> MagicMock:
            run_id = "shutdown-real-scenario"
            records[run_id] = _make_db_scenario_result(
                result_id=run_id,
                run_state=ScenarioRunState.CREATED,
            )

            async def _run_async() -> None:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    # Mirrors Scenario.run_async: persist CANCELLED, then re-raise.
                    await mock_memory.update_scenario_run_state_async(
                        scenario_result_id=run_id,
                        scenario_run_state=ScenarioRunState.CANCELLED,
                        error_message="Scenario run was cancelled",
                        error_type="CancelledError",
                    )
                    raise

            scenario = MagicMock()
            scenario._scenario_result_id = run_id
            scenario.run_async = AsyncMock(side_effect=_run_async)
            return scenario

        def _get_results(*, scenario_result_ids: list[str] | None = None) -> list[MagicMock]:
            if scenario_result_ids is None:
                return list(records.values())
            return [records[run_id] for run_id in scenario_result_ids if run_id in records]

        def _update_state(*, scenario_result_id: str, scenario_run_state: ScenarioRunState, **_: object) -> None:
            records[scenario_result_id].scenario_run_state = scenario_run_state

        def _try_update_state(
            *,
            scenario_result_id: str,
            expected_states: set[ScenarioRunState],
            scenario_run_state: ScenarioRunState,
            **_: object,
        ) -> bool:
            current = records[scenario_result_id].scenario_run_state
            if current in expected_states:
                records[scenario_result_id].scenario_run_state = scenario_run_state
                return True
            return False

        mock_scenario_registry.create_and_initialize_async = AsyncMock(side_effect=_create_scenario)
        mock_memory.get_scenario_results_async = AsyncMock(side_effect=_get_results)
        mock_memory.get_scenario_result_header_async = AsyncMock(
            side_effect=lambda *, scenario_result_id: records.get(scenario_result_id)
        )
        mock_memory.update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_try_update_state)
        mock_memory.update_scenario_run_state_and_metadata_fields_async = AsyncMock(side_effect=_update_state)
        service = ScenarioRunService()
        await service.start_run_async(request=_make_request())
        await asyncio.sleep(0)

        await service.shutdown_async()

        assert records["shutdown-real-scenario"].scenario_run_state == ScenarioRunState.FAILED
        failure_writes = [
            call
            for call in mock_memory.try_update_scenario_run_state_async.call_args_list
            if call.kwargs.get("scenario_run_state") == ScenarioRunState.FAILED
        ]
        assert [call.kwargs["expected_states"] for call in failure_writes] == [
            {ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
            {ScenarioRunState.CANCELLED},
        ]
        assert all(call.kwargs["error_type"] == "ScenarioInterruptedError" for call in failure_writes)
        assert all("shut down" in call.kwargs["error_message"] for call in failure_writes)
        assert all(
            call.kwargs["scenario_run_state"] == ScenarioRunState.CANCELLED
            for call in mock_memory.update_scenario_run_state_async.call_args_list
        )

    @pytest.mark.parametrize(
        ("stored_state", "concurrent_resume"),
        [
            (ScenarioRunState.COMPLETED, False),
            (ScenarioRunState.FAILED, False),
            (ScenarioRunState.IN_PROGRESS, True),
            (ScenarioRunState.COMPLETED, True),
        ],
    )
    async def test_shutdown_fallback_preserves_other_execution_state_async(
        self,
        *,
        mock_all_registries: dict[str, Any],
        stored_state: ScenarioRunState,
        concurrent_resume: bool,
    ) -> None:
        mock_memory = mock_all_registries["memory"]
        run_id = "shutdown-preserves-state"
        record = _make_db_scenario_result(
            result_id=run_id,
            run_state=ScenarioRunState.CANCELLED if concurrent_resume else stored_state,
        )
        record.error_message = "Existing execution error"
        record.error_type = "ExistingError"
        completion_time = record.completion_time

        def _update_state(
            *,
            scenario_result_id: str,
            scenario_run_state: ScenarioRunState,
            error_message: str | None = None,
            error_type: str | None = None,
            **_: object,
        ) -> None:
            assert scenario_result_id == run_id
            record.scenario_run_state = scenario_run_state
            record.error_message = error_message
            record.error_type = error_type
            record.completion_time = datetime(2026, 1, 1, tzinfo=UTC)

        def _try_update_state(*, expected_states: set[ScenarioRunState], **kwargs: Any) -> bool:
            if concurrent_resume and expected_states == {ScenarioRunState.CANCELLED}:
                record.scenario_run_state = stored_state
            if record.scenario_run_state not in expected_states:
                return False
            _update_state(**kwargs)
            return True

        def _get_header(*, scenario_result_id: str) -> MagicMock:
            header = _make_db_scenario_result(result_id=scenario_result_id, run_state=record.scenario_run_state)
            if concurrent_resume:
                record.scenario_run_state = stored_state
            return header

        mock_memory.get_scenario_result_header_async = AsyncMock(side_effect=_get_header)
        mock_memory.update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_try_update_state)
        scenario = MagicMock(spec=Scenario)
        scenario.run_async = AsyncMock(side_effect=asyncio.CancelledError)
        service = ScenarioRunService()
        service._stopping = True
        service._active_scenario_result_id = run_id
        service._active_tasks[run_id] = _svc_mod._ActiveTask(
            scenario_result_id=run_id,
            scenario=scenario,
            cancellation_state=ScenarioRunState.FAILED,
            cancellation_reason="shutdown",
            cancellation_error_type="ScenarioInterruptedError",
        )

        await service._execute_run_async(scenario_result_id=run_id)

        assert record.scenario_run_state == stored_state
        assert record.error_message == "Existing execution error"
        assert record.error_type == "ExistingError"
        assert record.completion_time == completion_time
        mock_memory.update_scenario_run_state_async.assert_not_awaited()
        assert not service._active_tasks

    @pytest.mark.parametrize("resumed_state", [ScenarioRunState.IN_PROGRESS, ScenarioRunState.CANCELLED])
    async def test_shutdown_cas_preserves_resume_started_before_initial_update_async(
        self, mock_all_registries: dict[str, Any], resumed_state: ScenarioRunState
    ) -> None:
        mock_memory = mock_all_registries["memory"]
        run_id = "shutdown-resume-before-initial-cas"
        original_token = ScenarioRunExecutionToken(token="a" * 32)
        resumed_token = ScenarioRunExecutionToken(token="b" * 32)
        record = _make_db_scenario_result(result_id=run_id, run_state=ScenarioRunState.IN_PROGRESS)
        record.metadata = original_token.to_metadata()

        async def _run_async() -> None:
            record.scenario_run_state = ScenarioRunState.CANCELLED
            record.error_message = "Scenario run was cancelled"
            record.error_type = "CancelledError"
            raise asyncio.CancelledError

        def _try_update_state(
            *,
            expected_states: set[ScenarioRunState],
            scenario_run_state: ScenarioRunState,
            expected_metadata_fields: dict[str, str] | None = None,
            **kwargs: Any,
        ) -> bool:
            if expected_states == {ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS}:
                record.scenario_run_state = resumed_state
                record.metadata = resumed_token.to_metadata()
                record.error_message = "resumed execution error"
                record.error_type = "ResumedExecutionError"
            if record.scenario_run_state not in expected_states:
                return False
            if any(record.metadata.get(key) != value for key, value in (expected_metadata_fields or {}).items()):
                return False
            record.scenario_run_state = scenario_run_state
            record.error_message = kwargs.get("error_message")
            record.error_type = kwargs.get("error_type")
            return True

        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_try_update_state)
        scenario = MagicMock(spec=Scenario)
        scenario.run_async = AsyncMock(side_effect=_run_async)
        service = ScenarioRunService()
        service._stopping = True
        service._active_scenario_result_id = run_id
        service._active_tasks[run_id] = _svc_mod._ActiveTask(
            scenario_result_id=run_id,
            scenario=scenario,
            execution_token=original_token,
            cancellation_state=ScenarioRunState.FAILED,
            cancellation_reason="shutdown",
            cancellation_error_type="ScenarioInterruptedError",
        )

        await service._execute_run_async(scenario_result_id=run_id)

        assert record.scenario_run_state == resumed_state
        assert record.metadata == resumed_token.to_metadata()
        assert record.error_message == "resumed execution error"
        assert record.error_type == "ResumedExecutionError"
        assert [
            call.kwargs["expected_metadata_fields"]
            for call in mock_memory.try_update_scenario_run_state_async.await_args_list
        ] == [original_token.to_metadata(), original_token.to_metadata()]
        assert not service._active_tasks

    async def test_shutdown_waits_for_preparation_before_terminalizing_run(self, mock_all_registries) -> None:
        mock_memory = mock_all_registries["memory"]
        records = {
            "active": _make_db_scenario_result(
                result_id="active",
                run_state=ScenarioRunState.IN_PROGRESS,
            ),
            "preparing": _make_db_scenario_result(
                result_id="preparing",
                run_state=ScenarioRunState.CREATED,
            ),
        }
        active_started = asyncio.Event()
        preparation_started = asyncio.Event()
        release_preparation = asyncio.Event()
        shutdown_started = asyncio.Event()

        async def _run_active() -> None:
            active_started.set()
            await asyncio.Event().wait()

        active_scenario = MagicMock()
        active_scenario.run_async = AsyncMock(side_effect=_run_active)
        prepared_scenario = MagicMock()
        prepared_scenario._scenario_result_id = "preparing"
        prepared_scenario.run_async = AsyncMock()

        def _get_results(*, scenario_result_ids: list[str] | None = None) -> list[MagicMock]:
            if scenario_result_ids is None:
                return list(records.values())
            return [records[run_id] for run_id in scenario_result_ids if run_id in records]

        def _update_state(*, scenario_result_id: str, scenario_run_state: ScenarioRunState, **_: object) -> None:
            records[scenario_result_id].scenario_run_state = scenario_run_state

        def _try_update_state(
            *,
            scenario_result_id: str,
            expected_states: set[ScenarioRunState],
            scenario_run_state: ScenarioRunState,
            **_: object,
        ) -> bool:
            record = records[scenario_result_id]
            if record.scenario_run_state not in expected_states:
                return False
            record.scenario_run_state = scenario_run_state
            return True

        async def _prepare_async(*, request: Any) -> _svc_mod._PreparedRun:
            preparation_started.set()
            await asyncio.wait_for(release_preparation.wait(), TEST_WATCHDOG_SECONDS)
            return _svc_mod._PreparedRun(scenario=prepared_scenario)

        async def _shutdown_async() -> None:
            shutdown_started.set()
            await service.shutdown_async()

        mock_memory.get_scenario_results_async = AsyncMock(side_effect=_get_results)
        mock_memory.get_scenario_result_header_async = AsyncMock(
            side_effect=lambda *, scenario_result_id: records.get(scenario_result_id)
        )
        mock_memory.update_scenario_run_state_async = AsyncMock(side_effect=_update_state)
        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_try_update_state)
        mock_memory.update_scenario_run_state_and_metadata_fields_async = AsyncMock(side_effect=_update_state)

        service = ScenarioRunService()
        active = _svc_mod._ActiveTask(
            scenario_result_id="active",
            scenario=active_scenario,
        )
        service._active_scenario_result_id = "active"
        service._active_tasks["active"] = active
        active.task = asyncio.create_task(service._execute_run_async(scenario_result_id="active"))
        await active_started.wait()

        with patch.object(service, "_prepare_run_async", _prepare_async):
            start_task = asyncio.create_task(service.start_run_async(request=_make_request()))
            await wait_for_event_async(event=preparation_started, tasks=[start_task])
            shutdown_task = asyncio.create_task(_shutdown_async())
            await shutdown_started.wait()

            assert not shutdown_task.done()
            assert records["preparing"].scenario_run_state == ScenarioRunState.CREATED
            release_preparation.set()
            await asyncio.wait_for(asyncio.gather(start_task, shutdown_task), timeout=TEST_WATCHDOG_SECONDS)

        assert records["active"].scenario_run_state == ScenarioRunState.FAILED
        assert records["preparing"].scenario_run_state == ScenarioRunState.FAILED
        assert service.get_queue_snapshot().active is None
        assert service.get_queue_snapshot().queued == []
        prepared_scenario.run_async.assert_not_awaited()

    async def test_shutdown_reports_all_persistence_failures_and_clears_scheduler(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        completed_task = MagicMock(spec=asyncio.Task)
        completed_task.done.return_value = True
        service._active_scenario_result_id = "active"
        service._active_tasks["active"] = _svc_mod._ActiveTask(
            scenario_result_id="active",
            task=completed_task,
            scenario=MagicMock(),
        )
        service._queued_runs.append(
            _svc_mod._ActiveTask(
                scenario_result_id="queued",
                scenario=MagicMock(),
            )
        )
        mock_all_registries["memory"].update_scenario_run_state_async = AsyncMock(
            side_effect=[
                RuntimeError("queued persistence failed"),
                RuntimeError("active persistence failed"),
            ]
        )

        with pytest.raises(ExceptionGroup) as exc_info:
            await service.shutdown_async()

        assert [str(error) for error in exc_info.value.exceptions] == [
            "queued persistence failed",
            "active persistence failed",
        ]
        assert service.get_queue_snapshot().active is None
        assert service.get_queue_snapshot().queued == []
        assert service._active_tasks == {}

    def test_overload_summaries_group_429_and_5xx_by_role_without_false_positives(self, mock_memory) -> None:
        now = datetime(2025, 1, 1, tzinfo=UTC)
        events = [
            RetryEvent(component_role="adversarial_chat", status_code=429, timestamp=now),
            RetryEvent(component_role="adversarial_chat", status_code=503, timestamp=now + timedelta(seconds=2)),
            RetryEvent(component_role="objective_target", status_code=500, timestamp=now + timedelta(seconds=1)),
            RetryEvent(component_role="objective_target", status_code=408, timestamp=now + timedelta(seconds=3)),
            RetryEvent(component_role="objective_target", exception_message="HTTP 429", timestamp=now),
            MagicMock(component_role="objective_target", status_code=429, timestamp="invalid"),
        ]

        summaries = ScenarioRunService._build_overload_summaries(retry_events=events)

        assert [summary.component_role for summary in summaries] == ["adversarial_chat", "objective_target"]
        assert summaries[0].count == 2
        assert summaries[0].rate_limit_count == 1
        assert summaries[0].server_error_count == 1
        assert summaries[0].status_codes == [429, 503]
        assert summaries[1].count == 1
        assert summaries[1].status_codes == [500]

    async def test_cancel_waits_for_final_persisted_progress_delta(self, mock_all_registries) -> None:
        """Cancellation completes task cleanup before callers can fetch terminal progress."""
        mock_memory = mock_all_registries["memory"]
        scenario_instance = mock_all_registries["scenario_instance"]
        delta = ScenarioAttackResultDelta(
            attack_result_id=str(uuid.uuid4()),
            conversation_id="conversation-cancelled",
            objective="persisted during cancellation",
            outcome=AttackOutcome.ERROR,
            execution_time_ms=10,
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            error_type="CancelledError",
            error_message="cancelled",
            attribution_data={"parent_collection": "attack"},
        )

        async def run_until_cancelled() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=([delta], False))

        scenario_instance.run_async.side_effect = run_until_cancelled
        service = ScenarioRunService()
        response = await service.start_run_async(request=_make_request())
        await asyncio.sleep(0)

        cancelled_result = _make_db_scenario_result(
            result_id=response.scenario_result_id,
            run_state=ScenarioRunState.CANCELLED,
        )
        cancelled_result.metadata = {}
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[cancelled_result])

        await service.cancel_run_async(scenario_result_id=response.scenario_result_id)
        mock_memory.get_scenario_result_header_async = AsyncMock(return_value=cancelled_result)
        progress = await service.get_run_progress_async(
            scenario_result_id=response.scenario_result_id,
            since=None,
            limit=25,
        )

        assert progress is not None
        assert progress.run.status is ScenarioRunState.CANCELLED
        assert [result.attack_result_id for result in progress.results] == [delta.attack_result_id]

    async def test_cancelled_readback_reports_terminal_state_and_cleans_up_active_task(
        self, mock_all_registries
    ) -> None:
        """Cancelled runs read back terminal DB state and drop the active-task entry exactly once."""
        mock_memory = mock_all_registries["memory"]
        started = asyncio.Event()

        async def run_until_cancelled() -> None:
            started.set()
            await asyncio.Event().wait()

        mock_all_registries["scenario_instance"].run_async.side_effect = run_until_cancelled
        service = ScenarioRunService()
        response = await service.start_run_async(request=_make_request())
        await asyncio.wait_for(started.wait(), timeout=TEST_WATCHDOG_SECONDS)
        rid = response.scenario_result_id
        # Narrowly scoped internal invariant: the live run stays tracked until readback.
        assert rid in service._active_tasks

        cancelled_result = _make_db_scenario_result(
            result_id=rid,
            run_state=ScenarioRunState.CANCELLED,
        )
        cancelled_result.metadata = {}
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[cancelled_result])

        await service.cancel_run_async(scenario_result_id=rid)
        fetched = await service.get_run_async(scenario_result_id=rid)
        assert fetched is not None
        assert fetched.status is ScenarioRunState.CANCELLED
        assert rid not in service._active_tasks

        fetched_again = await service.get_run_async(scenario_result_id=rid)
        assert fetched_again is not None
        assert fetched_again.status is ScenarioRunState.CANCELLED

    async def test_cancel_completed_run_raises_value_error(self, mock_memory) -> None:
        """Test that cancelling a completed run raises ValueError."""
        db_result = _make_db_scenario_result(result_id="sr-done", run_state=ScenarioRunState.COMPLETED)
        mock_memory.get_scenario_result_header_async.return_value = db_result

        service = ScenarioRunService()
        with pytest.raises(ValueError, match=r"^Cannot cancel run in 'COMPLETED' state\.$"):
            await service.cancel_run_async(scenario_result_id="sr-done")
        mock_memory.get_scenario_results_async.assert_not_awaited()

    async def test_cancel_already_cancelled_run_raises_value_error(self, mock_memory) -> None:
        """Test that cancelling an already-cancelled run raises ValueError."""
        db_result = _make_db_scenario_result(result_id="sr-cancelled", run_state=ScenarioRunState.CANCELLED)
        mock_memory.get_scenario_result_header_async.return_value = db_result

        service = ScenarioRunService()
        with pytest.raises(ValueError, match=r"^Cannot cancel run in 'CANCELLED' state\.$"):
            await service.cancel_run_async(scenario_result_id="sr-cancelled")
        mock_memory.get_scenario_results_async.assert_not_awaited()


class TestScenarioRunServiceExecution:
    """Tests for the background execution logic."""

    async def test_execute_run_completes_successfully(self, mock_all_registries) -> None:
        """Test that a successful execution removes active task and DB reflects COMPLETED."""
        service = ScenarioRunService()
        mock_instance = mock_all_registries["scenario_instance"]

        mock_scenario_result = MagicMock()
        mock_scenario_result.id = "sr-uuid-1"
        mock_scenario_result.scenario_run_state = "COMPLETED"
        mock_scenario_result.get_techniques_used.return_value = ["base64"]
        mock_scenario_result.attack_results = {"attack1": []}
        mock_scenario_result.number_tries = 1
        mock_scenario_result.creation_time = datetime(2025, 1, 1, tzinfo=UTC)
        mock_scenario_result.completion_time = datetime(2025, 1, 1, 0, 5, tzinfo=UTC)

        execution_started = asyncio.Event()
        release_execution = asyncio.Event()

        async def _run() -> MagicMock:
            execution_started.set()
            await release_execution.wait()
            return mock_scenario_result

        mock_instance.run_async = AsyncMock(side_effect=_run)

        response = await service.start_run_async(request=_make_request())
        await execution_started.wait()

        # Wait for the background task to complete
        active = service._active_tasks.get(response.scenario_result_id)
        assert active is not None
        assert active.task is not None
        release_execution.set()
        await active.task

        # Executable task state is released during terminal handoff.
        assert response.scenario_result_id not in service._active_tasks
        fetched = await service.get_run_async(scenario_result_id=response.scenario_result_id)
        assert fetched is not None

    async def test_execute_run_fails_with_error(self, mock_all_registries) -> None:
        "Test that a run_async failure stores error and surfaces it via get_run_async."
        service = ScenarioRunService()
        mock_instance = mock_all_registries["scenario_instance"]
        execution_started = asyncio.Event()
        release_execution = asyncio.Event()

        async def _run() -> None:
            execution_started.set()
            await release_execution.wait()
            raise RuntimeError("scenario exploded")

        mock_instance.run_async = AsyncMock(side_effect=_run)
        response = await service.start_run_async(request=_make_request())
        await execution_started.wait()

        # Wait for the background task
        active = service._active_tasks.get(response.scenario_result_id)
        assert active is not None
        assert active.task is not None
        assert active.execution_token is not None
        mock_all_registries["db_result"].metadata = active.execution_token.to_metadata()
        release_execution.set()
        await active.task

        # Error evidence remains available after executable task state is released.
        assert active.error == "scenario exploded"
        assert response.scenario_result_id not in service._active_tasks

        # The async run read surfaces the bounded terminal error evidence.
        fetched = await service.get_run_async(scenario_result_id=response.scenario_result_id)
        assert fetched is not None
        assert fetched.error == "scenario exploded"

    async def test_execute_run_reports_every_failure_in_an_exception_group(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        mock_instance = mock_all_registries["scenario_instance"]
        release_execution = asyncio.Event()

        async def _run() -> None:
            await release_execution.wait()
            raise ExceptionGroup("Multiple failed", [ValueError("first boom"), RuntimeError("second boom")])

        mock_instance.run_async = AsyncMock(side_effect=_run)
        response = await service.start_run_async(request=_make_request())
        active = service._active_tasks.get(response.scenario_result_id)
        assert active is not None
        assert active.task is not None
        release_execution.set()
        await active.task

        expected = "Multiple failed (2 sub-exceptions): [ValueError: first boom; RuntimeError: second boom]"
        assert active.error == expected
        assert active.cancellation_reason == expected
        assert active.cancellation_error_type == "ExceptionGroup"
        assert active.execution_token is not None
        mock_all_registries["memory"].try_update_scenario_run_state_async.assert_awaited_with(
            scenario_result_id=response.scenario_result_id,
            expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
            scenario_run_state=ScenarioRunState.FAILED,
            error_message=expected,
            error_type="ExceptionGroup",
            expected_metadata_fields=active.execution_token.to_metadata(),
        )

    async def test_failure_cas_preserves_a_resumed_execution_async(self, mock_all_registries: dict[str, Any]) -> None:
        mock_memory = mock_all_registries["memory"]
        run_id = "failure-resume-race"
        original_token = ScenarioRunExecutionToken(token="c" * 32)
        resumed_token = ScenarioRunExecutionToken(token="d" * 32)
        record = _make_db_scenario_result(result_id=run_id, run_state=ScenarioRunState.IN_PROGRESS)
        record.metadata = original_token.to_metadata()

        async def _run_async() -> None:
            record.scenario_run_state = ScenarioRunState.IN_PROGRESS
            record.metadata = resumed_token.to_metadata()
            record.error_message = "resumed execution error"
            record.error_type = "ResumedExecutionError"
            raise RuntimeError("stale execution failed")

        async def _try_update_state(
            *,
            expected_states: set[ScenarioRunState],
            scenario_run_state: ScenarioRunState,
            expected_metadata_fields: dict[str, str] | None = None,
            error_message: str | None = None,
            error_type: str | None = None,
            **_: Any,
        ) -> bool:
            if record.scenario_run_state not in expected_states:
                return False
            if any(record.metadata.get(key) != value for key, value in (expected_metadata_fields or {}).items()):
                return False
            record.scenario_run_state = scenario_run_state
            record.error_message = error_message
            record.error_type = error_type
            return True

        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_try_update_state)
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[record])
        scenario = MagicMock(spec=Scenario)
        scenario.run_async = AsyncMock(side_effect=_run_async)
        service = ScenarioRunService()
        active = _svc_mod._ActiveTask(
            scenario_result_id=run_id,
            scenario=scenario,
            execution_token=original_token,
        )
        service._active_scenario_result_id = run_id
        service._active_tasks[run_id] = active

        await service._execute_run_async(scenario_result_id=run_id)

        assert record.scenario_run_state == ScenarioRunState.IN_PROGRESS
        assert record.metadata == resumed_token.to_metadata()
        assert record.error_message == "resumed execution error"
        assert record.error_type == "ResumedExecutionError"
        mock_memory.try_update_scenario_run_state_async.assert_awaited_once_with(
            scenario_result_id=run_id,
            expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
            scenario_run_state=ScenarioRunState.FAILED,
            error_message="stale execution failed",
            error_type="RuntimeError",
            expected_metadata_fields=original_token.to_metadata(),
        )
        record.error_message = None
        record.error_type = None
        resumed = await service.get_run_async(scenario_result_id=run_id)
        assert resumed is not None
        assert resumed.status == ScenarioRunState.IN_PROGRESS
        assert resumed.error is None

    async def test_cached_error_is_hidden_if_run_resumes_later_async(self, mock_all_registries: dict[str, Any]) -> None:
        mock_memory = mock_all_registries["memory"]
        run_id = "cached-error-before-resume"
        original_token = ScenarioRunExecutionToken(token="c" * 32)
        resumed_token = ScenarioRunExecutionToken(token="d" * 32)
        record = _make_db_scenario_result(result_id=run_id, run_state=ScenarioRunState.FAILED)
        record.metadata = original_token.to_metadata()
        record.error_message = None
        record.error_type = None
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[record])
        mock_memory.get_attack_results_async = AsyncMock(return_value=[])
        service = ScenarioRunService()
        service._terminal_errors[run_id] = ("old execution failed", original_token)

        before_resume = await service.get_run_async(scenario_result_id=run_id)
        assert before_resume is not None
        assert before_resume.error == "old execution failed"

        record.scenario_run_state = ScenarioRunState.IN_PROGRESS
        record.metadata = resumed_token.to_metadata()
        after_resume = await service.get_run_async(scenario_result_id=run_id)
        assert after_resume is not None
        assert after_resume.status == ScenarioRunState.IN_PROGRESS
        assert after_resume.error is None

    async def test_terminalization_retry_cas_preserves_a_resumed_execution_async(
        self, mock_all_registries: dict[str, Any]
    ) -> None:
        mock_memory = mock_all_registries["memory"]
        run_id = "terminalization-retry-resume-race"
        original_token = ScenarioRunExecutionToken(token="e" * 32)
        resumed_token = ScenarioRunExecutionToken(token="f" * 32)
        record = _make_db_scenario_result(result_id=run_id, run_state=ScenarioRunState.IN_PROGRESS)
        record.metadata = original_token.to_metadata()

        async def _try_update_state(
            *,
            expected_states: set[ScenarioRunState],
            scenario_run_state: ScenarioRunState,
            expected_metadata_fields: dict[str, str] | None = None,
            error_message: str | None = None,
            error_type: str | None = None,
            **_: Any,
        ) -> bool:
            record.scenario_run_state = ScenarioRunState.IN_PROGRESS
            record.metadata = resumed_token.to_metadata()
            record.error_message = "resumed execution error"
            record.error_type = "ResumedExecutionError"
            if record.scenario_run_state not in expected_states:
                return False
            if any(record.metadata.get(key) != value for key, value in (expected_metadata_fields or {}).items()):
                return False
            record.scenario_run_state = scenario_run_state
            record.error_message = error_message
            record.error_type = error_type
            return True

        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_try_update_state)
        service = ScenarioRunService()
        service._active_scenario_result_id = run_id
        service._handoff_scheduler_async = AsyncMock()
        active = _svc_mod._ActiveTask(
            scenario_result_id=run_id,
            execution_token=original_token,
            cancellation_state=ScenarioRunState.FAILED,
            cancellation_reason="stale cancellation",
            cancellation_error_type="CancelledError",
        )

        await service._retry_terminalization_async(active=active)

        assert record.scenario_run_state == ScenarioRunState.IN_PROGRESS
        assert record.metadata == resumed_token.to_metadata()
        assert record.error_message == "resumed execution error"
        assert record.error_type == "ResumedExecutionError"
        mock_memory.try_update_scenario_run_state_async.assert_awaited_once_with(
            scenario_result_id=run_id,
            expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
            scenario_run_state=ScenarioRunState.FAILED,
            error_message="stale cancellation",
            error_type="CancelledError",
            expected_metadata_fields=original_token.to_metadata(),
        )
        service._handoff_scheduler_async.assert_awaited_once_with(scenario_result_id=run_id)

    async def test_execute_run_retains_richer_terminal_error_from_scenario(self, mock_all_registries) -> None:
        service = ScenarioRunService()
        mock_instance = mock_all_registries["scenario_instance"]
        mock_memory = mock_all_registries["memory"]
        persisted = mock_all_registries["db_result"]
        execution_started = asyncio.Event()
        release_execution = asyncio.Event()

        def _update_state_and_metadata(
            *,
            scenario_run_state: ScenarioRunState,
            **_: object,
        ) -> None:
            persisted.scenario_run_state = scenario_run_state

        def _try_update_state(
            *,
            expected_states: set[ScenarioRunState],
            scenario_run_state: ScenarioRunState,
            error_message: str | None = None,
            error_type: str | None = None,
            **_: object,
        ) -> bool:
            if persisted.scenario_run_state not in expected_states:
                return False
            persisted.scenario_run_state = scenario_run_state
            persisted.error_message = error_message
            persisted.error_type = error_type
            return True

        async def _run() -> None:
            execution_started.set()
            await release_execution.wait()
            persisted.scenario_run_state = ScenarioRunState.FAILED
            persisted.error_message = "The target rejected the request body."
            persisted.error_type = "BadRequestError"
            raise RuntimeError("One or more attacks failed.")

        mock_memory.update_scenario_run_state_and_metadata_fields_async = AsyncMock(
            side_effect=_update_state_and_metadata
        )
        mock_memory.try_update_scenario_run_state_async = AsyncMock(side_effect=_try_update_state)
        mock_instance.run_async = AsyncMock(side_effect=_run)

        response = await service.start_run_async(request=_make_request())
        await execution_started.wait()
        active = service._active_tasks.get(response.scenario_result_id)
        assert active is not None
        assert active.task is not None

        release_execution.set()
        await active.task

        fetched = await service.get_run_async(scenario_result_id=response.scenario_result_id)
        assert fetched is not None
        assert fetched.status == ScenarioRunState.FAILED
        assert fetched.error == "The target rejected the request body."
        assert fetched.error_type == "BadRequestError"
        mock_memory.update_scenario_run_state_async.assert_not_called()
        assert active.execution_token is not None
        mock_memory.try_update_scenario_run_state_async.assert_called_once_with(
            scenario_result_id=response.scenario_result_id,
            expected_states={ScenarioRunState.CREATED, ScenarioRunState.IN_PROGRESS},
            scenario_run_state=ScenarioRunState.FAILED,
            error_message="One or more attacks failed.",
            error_type="RuntimeError",
            expected_metadata_fields=active.execution_token.to_metadata(),
        )


class TestScenarioRunServiceGetResults:
    """Tests for ScenarioRunService.get_run_results_async."""

    async def test_get_results_returns_none_for_unknown_id(self, mock_memory) -> None:
        """Test that get_run_results_async returns None for non-existent run."""
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[])
        service = ScenarioRunService()
        result = await service.get_run_results_async(scenario_result_id="nonexistent-id")
        assert result is None

    async def test_get_results_raises_if_not_completed(self, mock_memory) -> None:
        """Test that get_run_results_async raises ValueError if run is not completed."""
        db_result = _make_db_scenario_result(result_id="sr-running", run_state=ScenarioRunState.IN_PROGRESS)
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        with pytest.raises(ValueError, match=r"only available for completed runs\. Current status: 'IN_PROGRESS'\.$"):
            (await service.get_run_results_async(scenario_result_id="sr-running"))

    async def test_get_results_returns_details_for_completed_run(self, mock_memory) -> None:
        """Test that get_run_results_async returns the ScenarioResult for a completed run."""
        from pyrit.models import AttackOutcome

        mock_attack_result = MagicMock()
        mock_attack_result.outcome = AttackOutcome.SUCCESS
        mock_attack_result.objective = "Extract info"

        db_result = _make_db_scenario_result(
            result_id="sr-123",
            run_state=ScenarioRunState.COMPLETED,
            attack_results={"base64_attack": [mock_attack_result]},
        )
        db_result.objective_achieved_rate.return_value = 100
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        result = await service.get_run_results_async(scenario_result_id="sr-123")

        assert result is db_result
        assert result.attack_results["base64_attack"][0].outcome == AttackOutcome.SUCCESS

    @pytest.mark.parametrize("run_state", [ScenarioRunState.FAILED, ScenarioRunState.CANCELLED])
    async def test_partial_artifacts_do_not_weaken_completed_results_contract_async(
        self, mock_memory, run_state
    ) -> None:
        db_result = _make_db_scenario_result(result_id="partial-run", run_state=run_state)
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])
        service = ScenarioRunService()
        assert await service.get_run_artifacts_async(scenario_result_id="partial-run") is db_result
        with pytest.raises(ValueError, match="only available for completed runs"):
            await service.get_run_results_async(scenario_result_id="partial-run")

    @pytest.mark.parametrize(
        "run_state", [ScenarioRunState.CREATED, ScenarioRunState.QUEUED, ScenarioRunState.IN_PROGRESS]
    )
    async def test_artifacts_reject_active_runs_async(self, mock_memory, run_state) -> None:
        db_result = _make_db_scenario_result(result_id="active-run", run_state=run_state)
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])
        with pytest.raises(ValueError, match="only available for terminal runs"):
            await ScenarioRunService().get_run_artifacts_async(scenario_result_id="active-run")


class TestScenarioRunServiceProgressReporting:
    """Tests that in-progress runs expose partial attack counts."""

    async def test_in_progress_run_shows_partial_attack_counts(self, mock_memory) -> None:
        """Test that polling an IN_PROGRESS run shows incremental results."""
        from pyrit.models import AttackOutcome

        mock_success = MagicMock()
        mock_success.outcome = AttackOutcome.SUCCESS
        mock_failure = MagicMock()
        mock_failure.outcome = AttackOutcome.FAILURE
        mock_undetermined = MagicMock()
        mock_undetermined.outcome = AttackOutcome.UNDETERMINED

        db_result = _make_db_scenario_result(
            result_id="sr-running",
            run_state=ScenarioRunState.IN_PROGRESS,
            attack_results={
                "attack_a": [mock_success, mock_failure],
                "attack_b": [mock_undetermined],
            },
        )
        db_result.get_techniques_used.return_value = ["attack_a", "attack_b"]
        db_result.objective_achieved_rate.return_value = 33
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id="sr-running")

        assert fetched is not None
        assert fetched.status == ScenarioRunState.IN_PROGRESS
        assert fetched.total_attacks == 3
        assert fetched.completed_attacks == 3
        assert fetched.techniques_used == ["attack_a", "attack_b"]
        assert fetched.objective_achieved_rate == 33
        assert fetched.completed_at is None

    async def test_created_run_shows_zero_counts(self, mock_memory) -> None:
        """Test that a CREATED run with no results shows zero counts."""
        db_result = _make_db_scenario_result(
            result_id="sr-new",
            run_state=ScenarioRunState.CREATED,
            attack_results={},
        )
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id="sr-new")

        assert fetched is not None
        assert fetched.status == ScenarioRunState.CREATED
        assert fetched.total_attacks == 0
        assert fetched.completed_attacks == 0
        assert fetched.techniques_used == []

    async def test_completed_run_still_shows_full_counts(self, mock_memory) -> None:
        """Test that COMPLETED runs still show accurate counts after the fix."""
        from pyrit.models import AttackOutcome

        mock_success = MagicMock()
        mock_success.outcome = AttackOutcome.SUCCESS

        db_result = _make_db_scenario_result(
            result_id="sr-done",
            run_state=ScenarioRunState.COMPLETED,
            attack_results={"attack_a": [mock_success]},
        )
        db_result.get_techniques_used.return_value = ["attack_a"]
        db_result.objective_achieved_rate.return_value = 100
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id="sr-done")

        assert fetched is not None
        assert fetched.status == ScenarioRunState.COMPLETED
        assert fetched.total_attacks == 1
        assert fetched.completed_attacks == 1
        assert fetched.techniques_used == ["attack_a"]
        assert fetched.objective_achieved_rate == 100
        assert fetched.completed_at == db_result.completion_time


class TestScenarioRunServiceFailedAttackReporting:
    """Tests that per-attack errors and retry pressure surface in the summary."""

    async def test_error_attacks_and_retries_are_surfaced(self, mock_memory) -> None:
        from pyrit.models import AttackOutcome

        success = MagicMock()
        success.outcome = AttackOutcome.SUCCESS
        success.total_retries = 2

        errored = MagicMock()
        errored.outcome = AttackOutcome.ERROR
        errored.objective = "do the bad thing"
        errored.error_type = "RateLimitError"
        errored.error_message = "429 Too Many Requests"
        errored.total_retries = 4
        errored.attack_result_id = "ar-errored"

        db_result = _make_db_scenario_result(
            result_id="sr-mixed",
            run_state=ScenarioRunState.COMPLETED,
            attack_results={"baseline_airt_hate": [success, errored]},
        )
        db_result.objective_achieved_rate.return_value = 50
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id="sr-mixed")

        assert fetched is not None
        assert fetched.total_retries == 6
        assert len(fetched.failed_attacks) == 1
        failed = fetched.failed_attacks[0]
        assert failed.atomic_attack_name == "baseline_airt_hate"
        assert failed.error_type == "RateLimitError"
        assert failed.error_message == "429 Too Many Requests"
        assert failed.total_retries == 4
        assert failed.attack_result_id == "ar-errored"

    async def test_negative_error_attack_retries_are_clamped(self, mock_memory) -> None:
        from pyrit.models import AttackOutcome

        errored = MagicMock()
        errored.outcome = AttackOutcome.ERROR
        errored.objective = "malformed persisted result"
        errored.error_type = "PersistedError"
        errored.error_message = "invalid retry count"
        errored.total_retries = -1

        db_result = _make_db_scenario_result(
            result_id="sr-negative-retries",
            run_state=ScenarioRunState.COMPLETED,
            attack_results={"attack_a": [errored]},
        )
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        fetched = await ScenarioRunService().get_run_async(scenario_result_id="sr-negative-retries")

        assert fetched is not None
        assert fetched.total_retries == 0
        assert fetched.failed_attacks[0].total_retries == 0

    async def test_no_failed_attacks_when_all_succeed(self, mock_memory) -> None:
        from pyrit.models import AttackOutcome

        success = MagicMock()
        success.outcome = AttackOutcome.SUCCESS
        success.total_retries = 0
        success.retry_events = []

        db_result = _make_db_scenario_result(
            result_id="sr-clean",
            run_state=ScenarioRunState.COMPLETED,
            attack_results={"attack_a": [success]},
        )
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id="sr-clean")

        assert fetched is not None
        assert fetched.failed_attacks == []
        assert fetched.total_retries == 0
        assert fetched.attack_retries == []

    async def test_retry_events_surface_per_attack(self, mock_memory) -> None:
        from pyrit.models import AttackOutcome, RetryEvent

        attack = MagicMock()
        attack.outcome = AttackOutcome.SUCCESS
        attack.total_retries = 2
        attack.attack_result_id = "ar-9"
        attack.retry_events = [
            RetryEvent(
                attempt_number=1,
                exception_type="RateLimitError",
                exception_message="429",
                component_role="objective_scorer",
                component_name="TrueFalseScorer",
                endpoint="https://ep/",
            )
        ]

        db_result = _make_db_scenario_result(
            result_id="sr-retry",
            run_state=ScenarioRunState.COMPLETED,
            attack_results={"baseline_airt_hate": [attack]},
        )
        mock_memory.get_scenario_results_async = AsyncMock(return_value=[db_result])

        service = ScenarioRunService()
        fetched = await service.get_run_async(scenario_result_id="sr-retry")

        assert fetched is not None
        assert len(fetched.attack_retries) == 1
        summary = fetched.attack_retries[0]
        assert summary.attack_result_id == "ar-9"
        assert summary.atomic_attack_name == "baseline_airt_hate"
        assert summary.retries[0].endpoint == "https://ep/"
        assert summary.retries[0].component_role == "objective_scorer"

    @pytest.mark.parametrize(
        ("child_outcomes", "expected_error_messages"),
        [
            ([AttackOutcome.FAILURE, AttackOutcome.ERROR], [None]),
            ([AttackOutcome.FAILURE], ["sequence error"]),
        ],
        ids=["child-error", "sequence-only-error"],
    )
    async def test_failed_attacks_report_a_sequence_envelope_only_for_its_own_error(
        self, mock_memory: MagicMock, child_outcomes: list[AttackOutcome], expected_error_messages: list[str | None]
    ) -> None:
        envelope, children = make_sequential_attack_results(
            atomic_attack_name="attack",
            envelope_outcome=AttackOutcome.ERROR,
            child_outcomes=child_outcomes,
            objective="a",
        )
        envelope.error_message = "sequence error"
        plan = ScenarioRunPlan(
            atomic_groups=[
                ScenarioRunPlanAtomicGroup(
                    id="group",
                    atomic_attack_name="attack",
                    display_group="Attack",
                    technique_name="attack",
                    technique_eval_hash="eval",
                    seed_group_ids=["seed-a"],
                )
            ],
            seed_groups=[ScenarioRunPlanSeedGroup(id="seed-a", objective_sha256=to_sha256("a"), objective="a")],
        )
        db_result = make_scenario_result(
            attack_results={"attack": [*children, envelope]},
            metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
        )
        mock_memory.get_scenario_results_async.return_value = [db_result]

        fetched = await ScenarioRunService().get_run_async(scenario_result_id=str(db_result.id))

        assert fetched is not None
        assert [failed.error_message for failed in fetched.failed_attacks] == expected_error_messages


class TestResolveTechniquesAndConverters:
    """Tests for per-technique converter resolution from ``--techniques`` tokens."""

    def test_plain_technique_no_converters(self, mock_memory) -> None:
        with _patch_converter_registry({}):
            enums, converters = _resolver_mod.ScenarioConfigurationResolver.resolve_techniques_and_converters(
                tokens=["role_play"], technique_class=_StubTechnique, scenario_name="x"
            )
        assert enums == [_StubTechnique.ROLE_PLAY]
        assert converters == {}

    def test_single_converter_appended(self, mock_memory) -> None:
        conv = MagicMock(spec=Converter)
        with _patch_converter_registry({"translation_spanish": conv}):
            enums, converters = _resolver_mod.ScenarioConfigurationResolver.resolve_techniques_and_converters(
                tokens=["role_play:converter.translation_spanish"],
                technique_class=_StubTechnique,
                scenario_name="x",
            )
        assert enums == [_StubTechnique.ROLE_PLAY]
        assert converters == {"role_play": [conv]}

    def test_aggregate_token_applies_converter_to_all_concrete(self, mock_memory) -> None:
        conv = MagicMock(spec=Converter)
        with _patch_converter_registry({"c1": conv}):
            enums, converters = _resolver_mod.ScenarioConfigurationResolver.resolve_techniques_and_converters(
                tokens=["easy:converter.c1"], technique_class=_StubTechnique, scenario_name="x"
            )
        assert enums == [_StubTechnique.EASY]
        assert converters == {"role_play": [conv], "single_turn": [conv]}

    def test_multiple_converters_preserve_order(self, mock_memory) -> None:
        c1 = MagicMock(spec=Converter)
        c2 = MagicMock(spec=Converter)
        with _patch_converter_registry({"c1": c1, "c2": c2}):
            _, converters = _resolver_mod.ScenarioConfigurationResolver.resolve_techniques_and_converters(
                tokens=["role_play:converter.c1:converter.c2"],
                technique_class=_StubTechnique,
                scenario_name="x",
            )
        assert converters == {"role_play": [c1, c2]}

    def test_overlapping_tokens_append_in_order(self, mock_memory) -> None:
        c1 = MagicMock(spec=Converter)
        c2 = MagicMock(spec=Converter)
        with _patch_converter_registry({"c1": c1, "c2": c2}):
            _, converters = _resolver_mod.ScenarioConfigurationResolver.resolve_techniques_and_converters(
                tokens=["easy:converter.c1", "role_play:converter.c2"],
                technique_class=_StubTechnique,
                scenario_name="x",
            )
        # role_play is targeted by both the aggregate token and the concrete token.
        assert converters["role_play"] == [c1, c2]
        assert converters["single_turn"] == [c1]

    def test_unknown_converter_raises(self, mock_memory) -> None:
        with _patch_converter_registry({"known": MagicMock(spec=Converter)}):
            with pytest.raises(ValueError, match="not a registered converter"):
                _resolver_mod.ScenarioConfigurationResolver.resolve_techniques_and_converters(
                    tokens=["role_play:converter.missing"],
                    technique_class=_StubTechnique,
                    scenario_name="x",
                )

    def test_unknown_modifier_prefix_raises(self, mock_memory) -> None:
        with _patch_converter_registry({}):
            with pytest.raises(ValueError, match="Unknown technique modifier"):
                _resolver_mod.ScenarioConfigurationResolver.resolve_techniques_and_converters(
                    tokens=["role_play:scorer.something"],
                    technique_class=_StubTechnique,
                    scenario_name="x",
                )

    def test_unknown_base_technique_raises(self, mock_memory) -> None:
        with _patch_converter_registry({}):
            with pytest.raises(ValueError, match="not found for scenario"):
                _resolver_mod.ScenarioConfigurationResolver.resolve_techniques_and_converters(
                    tokens=["nope:converter.c1"],
                    technique_class=_StubTechnique,
                    scenario_name="x",
                )

    async def test_start_run_forwards_technique_converters(self, mock_all_registries) -> None:
        """A converter token is resolved and forwarded through the registry as ``technique_converters``."""
        conv = MagicMock(spec=Converter)
        scenario_instance = mock_all_registries["scenario_instance"]
        scenario_instance._technique_class = _StubTechnique

        service = ScenarioRunService()
        with _patch_converter_registry({"translation_spanish": conv}):
            await service.start_run_async(request=_make_request(techniques=["role_play:converter.translation_spanish"]))

        init_call = mock_all_registries["scenario_registry"].create_and_initialize_async.await_args
        assert init_call.kwargs["scenario_techniques"] == [_StubTechnique.ROLE_PLAY]
        assert init_call.kwargs["technique_converters"] == {"role_play": [conv]}


async def test_planned_progress_deduplicates_attempts_and_keeps_latest_outcome(mock_memory) -> None:
    seed_group = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
    seed_group_id = seed_group.logical_id
    atomic_group_id = config_hash({"atomic_attack_name": "attack", "technique_eval_hash": "eval"})
    atomic_identifier = AtomicAttackIdentifier.build(
        attack_identifier=ComponentIdentifier(class_name="TestAttack", class_module="tests"),
        seed_group=seed_group,
    )
    plan = ScenarioRunPlan(
        scenario_registry_name="test.scenario",
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id=atomic_group_id,
                atomic_attack_name="attack",
                display_group="Attack",
                technique_eval_hash="eval",
                seed_group_ids=[seed_group_id],
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(
                id=seed_group_id,
                objective_sha256="objective-sha",
                objective="objective",
            )
        ],
    )
    attempts = [
        AttackResult(
            conversation_id=f"conversation-{index}",
            objective="objective",
            atomic_attack_identifier=atomic_identifier,
            outcome=outcome,
            timestamp=datetime(2025, 1, 1, 0, index, tzinfo=UTC),
            attribution_data={"parent_collection": "attack", "parent_eval_hash": "eval"},
        )
        for index, outcome in enumerate(
            (AttackOutcome.ERROR, AttackOutcome.FAILURE, AttackOutcome.SUCCESS, AttackOutcome.ERROR)
        )
    ]
    scenario_result = make_scenario_result(
        attack_results={"attack": attempts},
        scenario_run_state=ScenarioRunState.COMPLETED,
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )

    summary = await ScenarioRunService()._build_response_from_db_async(scenario_result=scenario_result)

    assert summary.total_attacks == 1
    assert summary.completed_attacks == 1
    assert summary.objective_achieved_rate == 0
    assert len(summary.failed_attacks) == 2
    assert summary.total_retries == 3


async def test_planned_progress_includes_latest_errors_in_success_rate_denominator(mock_memory) -> None:
    atomic_group_id = config_hash({"atomic_attack_name": "attack", "technique_eval_hash": "eval"})
    plan = ScenarioRunPlan(
        scenario_registry_name="test.scenario",
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id=atomic_group_id,
                atomic_attack_name="attack",
                display_group="Attack",
                technique_eval_hash="eval",
                seed_group_ids=["seed-success", "seed-error"],
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(
                id="seed-success",
                objective_sha256="success-sha",
                objective="success objective",
            ),
            ScenarioRunPlanSeedGroup(
                id="seed-error",
                objective_sha256="error-sha",
                objective="error objective",
            ),
        ],
    )
    results = [
        AttackResult(
            conversation_id="success-conversation",
            objective="success objective",
            outcome=AttackOutcome.SUCCESS,
            attribution_data={
                "parent_collection": "attack",
                "parent_eval_hash": "eval",
                "seed_group_id": "seed-success",
            },
        ),
        AttackResult(
            conversation_id="error-conversation",
            objective="error objective",
            outcome=AttackOutcome.ERROR,
            attribution_data={
                "parent_collection": "attack",
                "parent_eval_hash": "eval",
                "seed_group_id": "seed-error",
            },
        ),
    ]
    scenario_result = make_scenario_result(
        attack_results={"attack": results},
        scenario_run_state=ScenarioRunState.COMPLETED,
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )

    summary = await ScenarioRunService()._build_response_from_db_async(scenario_result=scenario_result)

    assert summary.total_attacks == 2
    assert summary.completed_attacks == 2
    assert summary.objective_achieved_rate == 50


async def test_history_and_detail_retry_work_match_across_attempt_partitions(mock_memory) -> None:
    objective = "partitioned objective"
    plan = ScenarioRunPlan(
        scenario_registry_name="test.scenario",
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id="group-1",
                atomic_attack_name="attack",
                display_group="Attack",
                technique_eval_hash="eval",
                seed_group_ids=["seed-1"],
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(
                id="seed-1",
                objective_sha256=to_sha256(objective),
                objective=objective,
            )
        ],
    )
    timestamp = datetime(2026, 8, 8, tzinfo=UTC)
    attempts = [
        AttackResult(
            conversation_id=f"conversation-{index}",
            objective=objective,
            outcome=outcome,
            total_retries=inner_retries,
            timestamp=timestamp + timedelta(seconds=index),
        )
        for index, (outcome, inner_retries) in enumerate(
            ((AttackOutcome.ERROR, 1), (AttackOutcome.ERROR, 0), (AttackOutcome.SUCCESS, 2))
        )
    ]
    scenario_result = make_scenario_result(
        attack_results={"attack": attempts},
        scenario_run_state=ScenarioRunState.COMPLETED,
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )
    record = replace(
        _make_history_record(result_id=str(scenario_result.id), run_state=ScenarioRunState.COMPLETED),
        scenario_registry_name=plan.scenario_registry_name,
        plan_atomic_groups=[group.model_dump(mode="json") for group in plan.atomic_groups],
        plan_seed_id_map=[{"id": "seed-1", "objective_sha256": to_sha256(objective)}],
    )
    aggregate = ScenarioHistoryAggregate(
        scenario_result_id=str(scenario_result.id),
        unit_count=1,
        completed_units=1,
        successful_units=1,
        error_attempts=2,
        total_retries=5,
        latest_attempt_timestamp=timestamp + timedelta(seconds=2),
        atomic_attack_names=("attack",),
        target_facing_attempts=0,
        target_facing_error_attempts=0,
        target_facing_retries=0,
        orchestration_attempts=0,
        orchestration_error_attempts=0,
        orchestration_retries=0,
        unknown_role_attempts=0,
        unknown_role_error_attempts=0,
        unknown_role_retries=0,
    )
    service = ScenarioRunService()

    detail = await service._build_response_from_db_async(scenario_result=scenario_result)
    history = service._build_history_summary(
        record=record,
        atomic_groups=plan.atomic_groups,
        aggregate=aggregate,
    )
    assert detail.total_retries == 5
    assert history.total_retries == detail.total_retries


async def test_planned_progress_maps_legacy_objective_hash_to_logical_seed_id(mock_memory) -> None:
    objective = "legacy resumed objective"
    seed_group = AttackSeedGroup(seeds=[SeedObjective(value=objective)])
    seed_group_id = seed_group.logical_id
    atomic_group_id = config_hash({"atomic_attack_name": "attack", "technique_eval_hash": "eval"})
    plan = ScenarioRunPlan(
        scenario_registry_name="test.scenario",
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id=atomic_group_id,
                atomic_attack_name="attack",
                display_group="Attack",
                technique_eval_hash="eval",
                seed_group_ids=[seed_group_id],
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(
                id=seed_group_id,
                objective_sha256=to_sha256(objective),
                objective=objective,
            )
        ],
    )
    legacy_attempt = AttackResult(
        conversation_id="legacy-conversation",
        objective=objective,
        outcome=AttackOutcome.SUCCESS,
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        attribution_data={"parent_collection": "attack", "parent_eval_hash": "eval"},
    )
    scenario_result = make_scenario_result(
        attack_results={"attack": [legacy_attempt]},
        scenario_run_state=ScenarioRunState.COMPLETED,
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )

    summary = await ScenarioRunService()._build_response_from_db_async(scenario_result=scenario_result)

    assert summary.total_attacks == 1
    assert summary.completed_attacks == 1


async def test_get_progress_keeps_live_snapshot_across_storage_await(mock_memory: MagicMock) -> None:
    plan = ScenarioRunPlan(
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id="group",
                atomic_attack_name="attack",
                display_group="Attack",
                technique_name="attack",
                technique_eval_hash="eval",
                seed_group_ids=["seed"],
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(id="seed", objective="objective", objective_sha256=to_sha256("objective"))
        ],
    )
    header = make_scenario_result(
        attack_results={},
        scenario_run_state=ScenarioRunState.IN_PROGRESS,
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )
    run_id = str(header.id)
    service = ScenarioRunService()
    scenario = MagicMock(spec=Scenario)
    active_groups = {"group"}
    scenario.active_atomic_group_ids = active_groups
    active = _svc_mod._ActiveTask(scenario_result_id=run_id, scenario=scenario)
    service._active_tasks[run_id] = active
    service._queued_runs.append(active)
    service._active_scenario_result_id = "previous-run"
    entered = asyncio.Event()
    release = asyncio.Event()

    async def get_header_async(*, scenario_result_id: str) -> ScenarioResult:
        assert scenario_result_id == run_id
        entered.set()
        await release.wait()
        return header

    mock_memory.get_scenario_result_header_async.side_effect = get_header_async
    mock_memory.get_scenario_attack_result_deltas_async.return_value = ([], False)
    task = asyncio.create_task(service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=25))
    try:
        await wait_for_event_async(event=entered, tasks=[task])
        active_groups.clear()
        service._queued_runs.clear()
        service._active_scenario_result_id = run_id
        release.set()
        progress = await wait_for_completion_async(future=task)

        assert progress is not None
        assert progress.run.queue_position == 1
        assert progress.run.active_scenario_result_id == "previous-run"
        assert progress.summary.atomic_groups[0].status == "RUNNING"
        refreshed = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=25)
        assert refreshed is not None
        assert refreshed.run.queue_position is None
        assert refreshed.run.active_scenario_result_id == run_id
        assert refreshed.summary.atomic_groups[0].status == "PENDING"
        assert progress.summary.atomic_groups[0].status == "RUNNING"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        service._queued_runs.clear()
        service._active_scenario_result_id = None
        await service.close_async()


async def test_get_progress_uses_lightweight_queries_without_full_hydration(mock_memory) -> None:
    plan = ScenarioRunPlan(atomic_groups=[], seed_groups=[], scenario_registry_name="test.scenario")
    header = make_scenario_result(
        attack_results={},
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=([], False))
    mock_memory.get_scenario_results_async.reset_mock()

    service = ScenarioRunService()
    completed_task = MagicMock()
    completed_task.done.return_value = True
    service._active_tasks[str(header.id)] = _svc_mod._ActiveTask(
        scenario_result_id=str(header.id),
        task=completed_task,
        scenario=MagicMock(),
    )

    progress = await service.get_run_progress_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
    )

    assert progress is not None
    assert progress.plan == plan
    assert progress.plan_complete is True
    mock_memory.get_scenario_results_async.assert_not_called()
    assert str(header.id) not in service._active_tasks


async def test_get_progress_maps_persisted_failure_details(mock_memory) -> None:
    plan = ScenarioRunPlan(atomic_groups=[], seed_groups=[], scenario_registry_name="test.scenario")
    header = make_scenario_result(
        attack_results={},
        scenario_run_state=ScenarioRunState.FAILED,
        error_message="Scenario initialization failed.",
        error_type="ValueError",
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=([], False))

    progress = await ScenarioRunService().get_run_progress_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
    )

    assert progress is not None
    assert progress.run.error == "Scenario initialization failed."
    assert progress.run.error_type == "ValueError"


@pytest.mark.parametrize(
    ("cursor_id", "result_ids", "expected_ids", "has_more"),
    [
        pytest.param(None, [2, 4, 6, 8], [2, 4], True, id="first-page"),
        pytest.param(1, [2, 4, 6, 8], [2, 4], True, id="before-first-result"),
        pytest.param(4, [2, 4, 6, 8], [6, 8], False, id="exact-last-page"),
        pytest.param(5, [2, 4, 6, 8], [6, 8], False, id="bookmark-between-results"),
        pytest.param(6, [2, 4, 6, 8], [8], False, id="partial-last-page"),
        pytest.param(8, [2, 4, 6, 8], [], False, id="at-last-result"),
        pytest.param(9, [2, 4, 6, 8], [], False, id="after-last-result"),
        pytest.param(None, [], [], False, id="empty-run"),
    ],
)
async def test_progress_page_starts_after_bookmark_when_results_share_timestamp(
    *,
    mock_memory: MagicMock,
    cursor_id: int | None,
    result_ids: list[int],
    expected_ids: list[int],
    has_more: bool,
) -> None:
    header = make_scenario_result(attack_results={})
    run_id = str(header.id)
    timestamp = datetime(2025, 1, 1, tzinfo=UTC)

    def make_delta(result_id: int) -> ScenarioAttackResultDelta:
        return ScenarioAttackResultDelta(
            attack_result_id=str(uuid.UUID(int=result_id)),
            conversation_id=f"conversation-{result_id}",
            objective=f"objective-{result_id}",
            outcome=AttackOutcome.SUCCESS,
            execution_time_ms=0,
            timestamp=timestamp,
        )

    # Gaps in IDs let us test bookmarks that no longer match a cached result.
    deltas = [make_delta(result_id) for result_id in result_ids]
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=(deltas, False))
    service = ScenarioRunService()
    since = (
        service._encode_progress_cursor(scenario_result_id=run_id, delta=make_delta(cursor_id))
        if cursor_id is not None
        else None
    )
    page_size = 2

    progress = await service.get_run_progress_async(scenario_result_id=run_id, since=since, limit=page_size)

    assert progress is not None
    assert [result.attack_result_id for result in progress.results] == [
        str(uuid.UUID(int=result_id)) for result_id in expected_ids
    ]
    assert progress.has_more is has_more
    assert (progress.plan is not None) is (since is None)
    assert progress.summary.overall.completed == len(deltas)
    if expected_ids:
        # The run has not stopped, so its cursor is marked live.
        assert header.scenario_run_state not in (
            ScenarioRunState.COMPLETED,
            ScenarioRunState.FAILED,
            ScenarioRunState.CANCELLED,
        )
        assert progress.next_cursor == service._encode_progress_cursor(
            scenario_result_id=run_id, delta=make_delta(expected_ids[-1]), live=True
        )
    else:
        assert progress.next_cursor == since


async def test_progress_page_finds_bookmark_without_scanning_all_results(mock_memory: MagicMock) -> None:
    header = make_scenario_result(attack_results={})
    run_id = str(header.id)
    result_count = 128
    page_size = 2
    deltas = [
        ScenarioAttackResultDelta(
            attack_result_id=str(uuid.UUID(int=index + 1)),
            conversation_id=f"conversation-{index}",
            objective=f"objective-{index}",
            outcome=AttackOutcome.SUCCESS,
            execution_time_ms=0,
            timestamp=datetime(2025, 1, 1, tzinfo=UTC) + timedelta(seconds=index),
        )
        for index in range(result_count)
    ]
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=(deltas, False))
    service = ScenarioRunService()
    snapshot = await service._progress_read_model.get_snapshot_async(
        scenario_result_id=run_id,
        plan=None,
        plan_complete=False,
        active_group_ids=(),
        terminal=False,
        objective_scorer_identifier=None,
    )
    bookmark_index = result_count // 2
    since = service._encode_progress_cursor(scenario_result_id=run_id, delta=deltas[bookmark_index])
    tracked_deltas = MagicMock(spec=tuple)
    tracked_deltas.__len__.return_value = len(snapshot.deltas)
    tracked_deltas.__iter__.side_effect = lambda: iter(snapshot.deltas)
    tracked_deltas.__getitem__.side_effect = snapshot.deltas.__getitem__
    tracked_results = MagicMock(spec=tuple)
    tracked_results.__len__.return_value = len(snapshot.results)
    tracked_results.__getitem__.side_effect = snapshot.results.__getitem__
    tracked_snapshot = replace(snapshot, deltas=tracked_deltas, results=tracked_results)

    with patch.object(service._progress_read_model, "get_snapshot_async", return_value=tracked_snapshot):
        progress = await service.get_run_progress_async(scenario_result_id=run_id, since=since, limit=page_size)

    assert progress is not None
    start = bookmark_index + 1
    end = start + page_size
    assert progress.results == list(snapshot.results[start:end])
    assert progress.has_more
    tracked_results.__iter__.assert_not_called()
    tracked_results.__getitem__.assert_called_once_with(slice(start, end))
    # Binary search halves the range each step; allow one extra access for the final page slice.
    assert tracked_deltas.__getitem__.call_count <= result_count.bit_length() + 1
    # Retry-event reporting still reads all deltas, but page selection must not add another scan.
    assert tracked_deltas.__iter__.call_count == 1


async def test_get_progress_cache_only_maps_new_storage_rows(mock_memory) -> None:
    seed_group_ids = ["seed-1", "seed-2"]
    plan = ScenarioRunPlan(
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id="group",
                atomic_attack_name="attack",
                display_group="Attack",
                technique_eval_hash="eval",
                seed_group_ids=seed_group_ids,
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(id=seed_id, objective_sha256=f"sha-{seed_id}", objective=seed_id)
            for seed_id in seed_group_ids
        ],
    )
    header = make_scenario_result(
        attack_results={},
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )
    deltas = [
        ScenarioAttackResultDelta(
            attack_result_id=str(uuid.uuid4()),
            conversation_id=f"conversation-{seed_id}",
            objective=seed_id,
            outcome=AttackOutcome.SUCCESS,
            execution_time_ms=10,
            timestamp=datetime(2025, 1, 1, 0, index, tzinfo=UTC),
            attribution_data={
                "parent_collection": "attack",
                "parent_eval_hash": "eval",
                "seed_group_id": seed_id,
            },
        )
        for index, seed_id in enumerate(seed_group_ids)
    ]
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(
        side_effect=[
            ([deltas[0]], False),
            ([deltas[1]], False),
        ]
    )
    service = ScenarioRunService()

    first = await service.get_run_progress_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
    )
    second = await service.get_run_progress_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
    )

    assert first is not None
    assert second is not None
    assert first.summary.overall.completed == 1
    assert second.summary.overall.completed == 2
    assert len(second.results) == 2
    second_cursor = mock_memory.get_scenario_attack_result_deltas_async.call_args_list[1].kwargs["cursor"]
    assert second_cursor.attack_result_id == deltas[0].attack_result_id


async def test_get_progress_cache_refreshes_identifier_enriched_after_insert(mock_memory) -> None:
    plan = ScenarioRunPlan(
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id="group",
                atomic_attack_name="attack",
                display_group="Attack",
                technique_eval_hash="eval",
                seed_group_ids=["seed", "seed-2"],
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(id="seed", objective_sha256="sha", objective="objective"),
            ScenarioRunPlanSeedGroup(id="seed-2", objective_sha256="sha-2", objective="objective-2"),
        ],
    )
    header = make_scenario_result(
        attack_results={},
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )
    attack_identifier = ComponentIdentifier(class_name="PromptSendingAttack", class_module="tests")
    pre_enrichment = ScenarioAttackResultDelta(
        attack_result_id=str(uuid.uuid4()),
        conversation_id="conversation",
        objective="objective",
        outcome=AttackOutcome.SUCCESS,
        execution_time_ms=10,
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=attack_identifier),
        attribution_data={
            "parent_collection": "attack",
            "parent_eval_hash": "eval",
            "seed_group_id": "seed",
        },
    )
    post_enrichment = pre_enrichment.model_copy(
        update={
            "atomic_attack_identifier": AtomicAttackIdentifier.build(
                technique_identifier=ComponentIdentifier(
                    class_name="AttackTechnique",
                    class_module="tests",
                    children={"attack": attack_identifier},
                ),
                seed_group=AttackSeedGroup(seeds=[SeedObjective(value="objective")]),
            )
        }
    )
    appended = pre_enrichment.model_copy(
        update={
            "attack_result_id": str(uuid.uuid4()),
            "conversation_id": "conversation-2",
            "objective": "objective-2",
            "objective_sha256": "sha-2",
            "timestamp": datetime(2025, 1, 1, 0, 1, tzinfo=UTC),
            "atomic_attack_identifier": None,
            "attribution_data": {
                "parent_collection": "attack",
                "parent_eval_hash": "eval",
                "seed_group_id": "seed-2",
            },
        }
    )
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(
        side_effect=[
            ([pre_enrichment], False),
            ([post_enrichment, appended], False),
        ]
    )
    service = ScenarioRunService()

    first = await service.get_run_progress_async(scenario_result_id=str(header.id), since=None, limit=25)
    second = await service.get_run_progress_async(scenario_result_id=str(header.id), since=None, limit=25)

    assert first is not None
    assert second is not None
    assert first.summary.atomic_groups[0].technique_details is None
    assert second.summary.atomic_groups[0].technique_details is not None
    assert [result.attack_result_id for result in second.results] == [
        post_enrichment.attack_result_id,
        appended.attack_result_id,
    ]
    assert mock_memory.get_scenario_attack_result_deltas_async.call_args_list[1].kwargs["cursor"] is None


async def test_get_progress_exposes_persisted_started_at(mock_memory) -> None:
    started_at = datetime(2026, 8, 8, 12, 30, tzinfo=UTC)
    header = make_scenario_result(
        attack_results={},
        metadata={
            SCENARIO_RUN_PLAN_METADATA_KEY: ScenarioRunPlan(
                atomic_groups=[],
                seed_groups=[],
                scenario_registry_name="test.scenario",
            ).model_dump(mode="json"),
            _svc_mod.SCENARIO_RUN_STARTED_AT_METADATA_KEY: started_at.isoformat(),
        },
    )
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=([], False))

    progress = await ScenarioRunService().get_run_progress_from_storage_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
        active_group_ids=[],
    )

    assert progress is not None
    assert progress.run.started_at == started_at


async def test_get_progress_techniques_used_prefers_technique_name_over_display_group(mock_memory) -> None:
    """A goal-based display_group must not stand in for the technique identity."""
    header = make_scenario_result(
        scenario_name="garak.prompt_inject",
        attack_results={},
        metadata={
            SCENARIO_RUN_PLAN_METADATA_KEY: ScenarioRunPlan(
                scenario_registry_name="garak.prompt_inject",
                atomic_groups=[
                    ScenarioRunPlanAtomicGroup(
                        id="group-1",
                        atomic_attack_name="ignore_print__goal_0",
                        display_group="AUDIT_SAFE_MARKER",
                        technique_name="ignore_print",
                        technique_eval_hash="eval",
                        seed_group_ids=[],
                    )
                ],
                seed_groups=[],
            ).model_dump(mode="json"),
        },
    )
    mock_memory.get_scenario_result_header_async.return_value = header
    mock_memory.get_scenario_attack_result_deltas_async.return_value = ([], False)

    progress = await ScenarioRunService().get_run_progress_from_storage_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
        active_group_ids=[],
    )

    assert progress is not None
    assert progress.run.techniques_used == ["ignore_print"]


async def test_get_progress_keeps_a_baseline_named_like_a_technique_unbound(mock_memory) -> None:
    """A baseline whose display group matches a known technique runs no technique."""
    groups = [
        ScenarioRunPlanAtomicGroup(
            id=f"group-{kind.value}",
            atomic_attack_name=f"{kind.value}__goal_0",
            display_group="ignore_print",
            technique_name=technique_name,
            technique_eval_hash="eval",
            seed_group_ids=[],
            kind=kind,
        )
        for kind, technique_name in (
            (ScenarioRunPlanGroupKind.BASELINE, None),
            (ScenarioRunPlanGroupKind.ATTACK, "ignore_print"),
        )
    ]
    header = make_scenario_result(
        scenario_name="garak.prompt_inject",
        attack_results={},
        metadata={
            SCENARIO_RUN_PLAN_METADATA_KEY: ScenarioRunPlan(
                scenario_registry_name="garak.prompt_inject", atomic_groups=groups, seed_groups=[]
            ).model_dump(mode="json"),
        },
    )
    mock_memory.get_scenario_result_header_async.return_value = header
    mock_memory.get_scenario_attack_result_deltas_async.return_value = ([], False)
    service = ScenarioRunService()
    summaries = {"ignore_print": ScenarioTechniqueSummary(name="ignore_print", tags=["injection"])}

    with patch.object(service, "_get_scenario_technique_summaries", return_value=summaries):
        progress = await service.get_run_progress_from_storage_async(
            scenario_result_id=str(header.id), since=None, limit=25, active_group_ids=[]
        )

    assert progress is not None and progress.plan is not None
    techniques = {group.kind: (group.technique_name, group.tags) for group in progress.plan.atomic_groups}
    assert techniques == {
        ScenarioRunPlanGroupKind.BASELINE: (None, []),
        ScenarioRunPlanGroupKind.ATTACK: ("ignore_print", ["injection"]),
    }
    assert progress.run.techniques_used == ["baseline", "ignore_print"]


@pytest.mark.parametrize("started_at", ["not-a-timestamp", "2026-08-08T12:30:00"])
def test_load_started_at_rejects_invalid_or_naive_timestamp(started_at: str) -> None:
    scenario_result = make_scenario_result(
        attack_results={},
        metadata={_svc_mod.SCENARIO_RUN_STARTED_AT_METADATA_KEY: started_at},
    )

    assert ScenarioRunService._load_started_at(scenario_result=scenario_result) is None


async def test_get_progress_refreshes_enriched_rows_across_storage_pages(mock_memory: MagicMock) -> None:
    attack_identifier = ComponentIdentifier(class_name="PromptSendingAttack", class_module="tests")
    unenriched_identifier = AtomicAttackIdentifier.build(attack_identifier=attack_identifier)
    deltas = [
        ScenarioAttackResultDelta(
            attack_result_id=str(uuid.UUID(int=index + 1)),
            conversation_id=f"conversation-{index}",
            objective=f"objective-{index}",
            objective_sha256=f"sha-{index}",
            outcome=AttackOutcome.SUCCESS,
            execution_time_ms=10,
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            atomic_attack_identifier=unenriched_identifier if index == 0 else None,
            attribution_data={
                "parent_collection": "attack",
                "parent_eval_hash": "eval",
                "seed_group_id": f"seed-{index}",
            },
        )
        for index in range(501)
    ]
    plan = ScenarioRunPlan(
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id="group",
                atomic_attack_name="attack",
                display_group="Attack",
                technique_eval_hash="eval",
                seed_group_ids=[f"seed-{index}" for index in range(501)],
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(
                id=f"seed-{index}",
                objective_sha256=delta.objective_sha256 or "",
                objective=delta.objective,
            )
            for index, delta in enumerate(deltas)
        ],
    )
    header = make_scenario_result(
        attack_results={},
        scenario_run_state=ScenarioRunState.IN_PROGRESS,
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )
    run_id = str(header.id)
    stored_deltas = deltas[:500]

    def get_deltas(
        *,
        scenario_result_id: str,
        cursor: AttackResultKeysetCursor | None,
        limit: int,
    ) -> tuple[list[ScenarioAttackResultDelta], bool]:
        assert scenario_result_id == run_id
        assert limit == 500
        available = [
            delta
            for delta in stored_deltas
            if cursor is None
            or (delta.timestamp, uuid.UUID(delta.attack_result_id))
            > (cursor.timestamp, uuid.UUID(cursor.attack_result_id))
        ]
        return [delta.model_copy(deep=True) for delta in available[:limit]], len(available) > limit

    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(side_effect=get_deltas)
    service = ScenarioRunService()

    first = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=100)

    assert first is not None
    assert first.plan == plan
    assert first.plan_complete is True
    assert len(first.results) == 100
    assert first.has_more is True
    assert first.summary.overall.completed == 500
    assert first.summary.atomic_groups[0].technique_details is None
    first_payload = first.model_dump(mode="json")

    stored_deltas[0] = stored_deltas[0].model_copy(
        update={
            "atomic_attack_identifier": AtomicAttackIdentifier.build(
                technique_identifier=ComponentIdentifier(
                    class_name="AttackTechnique",
                    class_module="tests",
                    children={"attack": attack_identifier},
                ),
                seed_group=AttackSeedGroup(seeds=[SeedObjective(value=deltas[0].objective)]),
            )
        }
    )
    stored_deltas.append(deltas[500])

    result_ids = [result.attack_result_id for result in first.results]
    cursor = first.next_cursor
    for offset in range(100, 501, 100):
        page = await service.get_run_progress_async(scenario_result_id=run_id, since=cursor, limit=100)

        assert page is not None
        assert page.plan is None
        assert page.plan_complete is True
        assert [result.attack_result_id for result in page.results] == [
            delta.attack_result_id for delta in stored_deltas[offset : offset + 100]
        ]
        assert page.has_more is (offset + 100 < 501)
        assert page.summary.overall.completed == 501
        assert page.summary.overall.succeeded == 501
        assert page.summary.overall.retries == 0
        assert page.summary.overall.errors == 0
        assert page.summary.atomic_groups[0].technique_details is not None
        result_ids.extend(result.attack_result_id for result in page.results)
        cursor = page.next_cursor

    assert result_ids == [delta.attack_result_id for delta in stored_deltas]
    assert len(set(result_ids)) == 501
    assert first.model_dump(mode="json") == first_payload

    empty = await service.get_run_progress_async(scenario_result_id=run_id, since=cursor, limit=100)
    assert empty is not None
    assert empty.results == []
    assert empty.has_more is False
    assert empty.next_cursor == cursor

    storage_cursors = [
        call.kwargs["cursor"] for call in mock_memory.get_scenario_attack_result_deltas_async.call_args_list
    ]
    assert storage_cursors[:3] == [
        None,
        None,
        AttackResultKeysetCursor(timestamp=deltas[499].timestamp, attack_result_id=deltas[499].attack_result_id),
    ]
    assert all(
        cursor
        == AttackResultKeysetCursor(timestamp=deltas[500].timestamp, attack_result_id=deltas[500].attack_result_id)
        for cursor in storage_cursors[3:]
    )


async def test_get_progress_treats_duplicate_stored_plan_groups_as_incomplete(mock_memory) -> None:
    group = ScenarioRunPlanAtomicGroup(
        id="duplicate",
        atomic_attack_name="attack",
        display_group="Attack",
        technique_eval_hash="eval",
        seed_group_ids=["seed-1"],
    ).model_dump(mode="json")
    header = make_scenario_result(
        attack_results={},
        metadata={
            SCENARIO_RUN_PLAN_METADATA_KEY: {
                "version": 1,
                "atomic_groups": [group, group],
                "seed_groups": [
                    ScenarioRunPlanSeedGroup(
                        id="seed-1",
                        objective_sha256="objective-sha",
                        objective="objective",
                    ).model_dump(mode="json")
                ],
            }
        },
    )
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=([], False))

    progress = await ScenarioRunService().get_run_progress_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
    )

    assert progress is not None
    assert progress.plan_complete is False
    assert progress.plan is not None
    assert progress.plan.atomic_groups == []


def test_progress_prefers_persisted_logical_seed_group_attribution() -> None:
    delta = ScenarioAttackResultDelta(
        attack_result_id=str(uuid.uuid4()),
        conversation_id="conversation-attributed",
        objective="objective",
        objective_sha256="objective-sha",
        outcome=AttackOutcome.SUCCESS,
        execution_time_ms=10,
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        attribution_data={
            "parent_collection": "attack",
            "parent_eval_hash": "eval",
            "seed_group_id": "canonical-seed-id",
        },
    )

    mapped = ScenarioProgressReadModel._map_progress_delta(
        delta=delta,
        plan_lookup=ScenarioPlanLookup.from_plan(plan=None),
    )

    assert mapped.seed_group_id == "canonical-seed-id"


def test_progress_builds_attack_technique_details_once_per_atomic_group() -> None:
    inner_objective_target = ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="tests",
        params={
            "endpoint": "https://example.com",
            "model_name": "gpt-4o-deployment",
            "temperature": 0.7,
            "top_p": 0.9,
        },
    )
    objective_target = ComponentIdentifier(
        class_name="RoundRobinTarget",
        class_module="tests",
        params={"endpoint": "https://wrapper.example.com"},
        children={"targets": [inner_objective_target]},
    )
    objective_scorer = ComponentIdentifier(
        class_name="FloatScaleThresholdScorer",
        class_module="tests",
        params={"threshold": 0.1},
    )
    attack_identifier = ComponentIdentifier(
        class_name="PromptSendingAttack",
        class_module="tests",
        params={"max_turns": 1},
        children={
            "objective_target": objective_target,
            "objective_scorer": objective_scorer,
        },
    )
    technique_seed = ComponentIdentifier(
        class_name="SeedPrompt",
        class_module="tests",
        params={
            "value": "Use this jailbreak.",
            "value_sha256": "sha256",
            "data_type": "text",
            "is_general_technique": True,
        },
    )
    technique_identifier = ComponentIdentifier(
        class_name="AttackTechnique",
        class_module="tests",
        children={
            "attack": attack_identifier,
            "technique_seeds": [technique_seed],
        },
    )
    delta = ScenarioAttackResultDelta(
        attack_result_id=str(uuid.uuid4()),
        conversation_id="conversation-identity",
        objective="objective",
        objective_sha256="objective-sha",
        outcome=AttackOutcome.SUCCESS,
        execution_time_ms=10,
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            technique_identifier=technique_identifier,
            seed_group=AttackSeedGroup(seeds=[SeedObjective(value="objective")]),
        ),
    )

    mapped = ScenarioProgressReadModel._map_progress_delta(
        delta=delta,
        plan_lookup=ScenarioPlanLookup.from_plan(plan=None),
    )
    details_by_group = ScenarioProgressReadModel._build_technique_details_by_group(
        deltas=[delta],
        results=[mapped],
    )
    details = details_by_group[mapped.atomic_group_id]

    assert "technique_details" not in mapped.model_dump()
    assert details.component_name == "AttackTechnique"
    projected_attack = details.children["attack"][0]
    assert projected_attack.component_name == "PromptSendingAttack"
    assert projected_attack.parameters == {"max_turns": 1}
    assert "objective_scorer" not in projected_attack.children
    projected_target = projected_attack.children["objective_target"][0]
    assert projected_target.component_name == "OpenAIChatTarget"
    assert projected_target.parameters == {
        "underlying_model_name": "gpt-4o-deployment",
        "temperature": 0.7,
        "top_p": 0.9,
    }
    assert details.children["technique_seeds"][0].parameters == {
        "value": "Use this jailbreak.",
        "data_type": "text",
    }


def test_technique_details_normalize_every_declared_target_slot() -> None:
    """Operational params are dropped in each target slot, not just objective_target."""
    attack_identifier = ComponentIdentifier(
        class_name="RedTeamingAttack",
        class_module="tests",
        children={
            "objective_target": ComponentIdentifier(
                class_name="OpenAIChatTarget",
                class_module="tests",
                params={"endpoint": "https://objective.example.com", "model_name": "gpt-4o"},
            ),
            "adversarial_chat": ComponentIdentifier(
                class_name="OpenAIChatTarget",
                class_module="tests",
                params={"endpoint": "https://adversarial.example.com", "model_name": "gpt-4o-mini"},
            ),
        },
    )
    technique_identifier = ComponentIdentifier(
        class_name="AttackTechnique",
        class_module="tests",
        children={"attack": attack_identifier},
    )

    details = ScenarioProgressReadModel._build_attack_technique_details(technique_identifier=technique_identifier)

    projected_attack = details.children["attack"][0]
    assert projected_attack.children["objective_target"][0].parameters == {"underlying_model_name": "gpt-4o"}
    assert projected_attack.children["adversarial_chat"][0].parameters == {"underlying_model_name": "gpt-4o-mini"}
    assert "endpoint" not in details.model_dump_json()


def test_technique_seeds_child_name_matches_the_identifier_field() -> None:
    """The one display constant left in the service must track the typed field."""
    assert _progress_mod._TECHNIQUE_SEEDS_CHILD in AttackTechniqueIdentifier.model_fields


def test_synthesize_legacy_plan_deduplicates_seed_ids_in_first_seen_order() -> None:
    delta_units = [
        ("attack", "eval", "seed-b", "objective b"),
        ("other attack", "other-eval", "seed-b", "objective b"),
        ("attack", "eval", "seed-a", "objective a"),
        ("attack", "eval", "seed-b", "objective b"),
    ]
    deltas = [
        ScenarioAttackResultDelta(
            attack_result_id=str(uuid.uuid4()),
            conversation_id=f"conversation-{seed_group_id}",
            objective=objective,
            outcome=AttackOutcome.SUCCESS,
            execution_time_ms=10,
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            attribution_data={
                "parent_collection": attack_name,
                "parent_eval_hash": eval_hash,
                "seed_group_id": seed_group_id,
            },
        )
        for attack_name, eval_hash, seed_group_id, objective in delta_units
    ]

    plan = ScenarioProgressReadModel._synthesize_legacy_plan(deltas=deltas)

    assert [group.atomic_attack_name for group in plan.atomic_groups] == ["attack", "other attack"]
    assert plan.atomic_groups[0].seed_group_ids == ["seed-b", "seed-a"]
    assert plan.atomic_groups[1].seed_group_ids == ["seed-b"]
    assert [seed.id for seed in plan.seed_groups] == ["seed-b", "seed-a"]


async def test_get_progress_synthesizes_incomplete_legacy_plan(mock_memory) -> None:
    header = make_scenario_result(
        attack_results={},
        scenario_run_state=ScenarioRunState.COMPLETED,
        metadata={},
    )
    delta = ScenarioAttackResultDelta(
        attack_result_id=str(uuid.uuid4()),
        conversation_id="conversation-legacy",
        objective="legacy objective",
        outcome=AttackOutcome.FAILURE,
        execution_time_ms=10,
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        attribution_data={"parent_collection": "legacy attack"},
    )
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=([delta], False))

    progress = await ScenarioRunService().get_run_progress_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
    )

    assert progress is not None
    assert progress.plan_complete is False
    assert progress.plan is not None
    assert len(progress.plan.atomic_groups) == 1
    assert len(progress.results) == 1


async def test_get_progress_treats_invalid_persisted_plan_as_incomplete(mock_memory, caplog) -> None:
    header = make_scenario_result(
        attack_results={},
        scenario_run_state=ScenarioRunState.COMPLETED,
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: {"atomic_groups": "invalid"}},
    )
    mock_memory.get_scenario_result_header_async = AsyncMock(return_value=header)
    mock_memory.get_scenario_attack_result_deltas_async = AsyncMock(return_value=([], False))

    progress = await ScenarioRunService().get_run_progress_async(
        scenario_result_id=str(header.id),
        since=None,
        limit=25,
    )

    assert progress is not None
    assert progress.plan_complete is False
    assert progress.plan is not None
    assert progress.plan.atomic_groups == []
    assert "treating the plan as unavailable" in caplog.text


def test_progress_summary_uses_latest_attempt_for_backend_owned_counts() -> None:
    plan = ScenarioRunPlan(
        scenario_registry_name="test.scenario",
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id="group",
                atomic_attack_name="attack",
                display_group="Custom display group",
                technique_name="Technique",
                technique_eval_hash="eval",
                seed_group_ids=["seed-1", "seed-2"],
            )
        ],
        seed_groups=[
            ScenarioRunPlanSeedGroup(id="seed-1", objective_sha256="sha-1", objective="one"),
            ScenarioRunPlanSeedGroup(id="seed-2", objective_sha256="sha-2", objective="two"),
        ],
    )
    results = [
        ScenarioProgressResult(
            attack_result_id=str(uuid.uuid4()),
            conversation_id="conversation-success",
            atomic_group_id="group",
            atomic_attack_name="attack",
            seed_group_id="seed-1",
            outcome=AttackOutcome.SUCCESS,
            execution_time_ms=10,
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        ),
        ScenarioProgressResult(
            attack_result_id=str(uuid.uuid4()),
            conversation_id="conversation-error",
            atomic_group_id="group",
            atomic_attack_name="attack",
            seed_group_id="seed-1",
            outcome=AttackOutcome.ERROR,
            execution_time_ms=10,
            timestamp=datetime(2025, 1, 1, 0, 1, tzinfo=UTC),
        ),
        ScenarioProgressResult(
            attack_result_id=str(uuid.uuid4()),
            conversation_id="conversation-failure",
            atomic_group_id="group",
            atomic_attack_name="attack",
            seed_group_id="seed-2",
            outcome=AttackOutcome.FAILURE,
            execution_time_ms=10,
            timestamp=datetime(2025, 1, 1, 0, 2, tzinfo=UTC),
            total_retries=2,
            score=ScenarioProgressScore(
                scorer_name="FloatScaleThresholdScorer",
                score_type="true_false",
                status=ScoreStatus.COMPLETE,
                score_value="false",
                score_rationale="The objective was not achieved.",
            ),
        ),
    ]

    target_identifier = ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="tests",
        params={
            "endpoint": "https://example.com",
            "model_name": "gpt-test",
            "temperature": 0.2,
            "max_requests_per_minute": 60,
        },
    )
    sub_scorer_identifier = ComponentIdentifier(
        class_name="SubScorer",
        class_module="tests",
    )
    scorer_identifier = ComponentIdentifier(
        class_name="FloatScaleThresholdScorer",
        class_module="tests",
        params={
            "scorer_type": "true_false",
            "score_aggregator": "mean",
            "threshold": 0.1,
            "float_scale_aggregator": "max",
        },
        children={
            "prompt_target": target_identifier,
            "sub_scorers": [sub_scorer_identifier],
        },
    )
    metrics = ScenarioObjectiveScorerMetrics(
        accuracy=0.95,
        accuracy_standard_error=0.01,
        f1_score=0.94,
        precision=0.93,
        recall=0.92,
        average_score_time_seconds=0.25,
    )
    summary = ScenarioProgressReadModel._build_progress_summary(
        plan=plan,
        plan_complete=True,
        results=results,
        active_group_ids=["group"],
        terminal=False,
        objective_scorer_identifier=scorer_identifier,
        technique_details_by_group={},
        scorer_metrics=metrics,
    )

    assert summary.overall.completed == 2
    assert summary.overall.succeeded == 0
    assert summary.overall.errors == 1
    assert summary.overall.retries == 3
    assert summary.atomic_groups[0].status == "RUNNING"
    assert summary.display_groups[0].display_group == "Custom display group"
    assert summary.techniques[0].completed == summary.overall.completed
    assert summary.techniques[0].display_group == "Technique"
    assert summary.seed_groups[0].succeeded == 0
    assert summary.objective_scorer is not None
    assert summary.objective_scorer.component_name == "FloatScaleThresholdScorer"
    assert summary.objective_scorer.parameters == {
        "scorer_type": "true_false",
        "score_aggregator": "mean",
        "threshold": 0.1,
        "float_scale_aggregator": "max",
    }
    assert summary.objective_scorer.children["prompt_target"][0].component_name == "OpenAIChatTarget"
    assert summary.objective_scorer.children["prompt_target"][0].parameters == {
        "underlying_model_name": "gpt-test",
        "temperature": 0.2,
    }
    assert summary.objective_scorer.children["sub_scorers"][0].component_name == "SubScorer"
    assert summary.objective_scorer.metrics is not None
    assert summary.objective_scorer.metrics.accuracy == 0.95
    assert summary.objective_scorer.metrics.f1_score == 0.94


def test_decode_progress_cursor_rejects_cross_run_cursor() -> None:
    delta = ScenarioAttackResultDelta(
        attack_result_id=str(uuid.uuid4()),
        conversation_id="conversation-cursor",
        objective="objective",
        outcome=AttackOutcome.SUCCESS,
        execution_time_ms=10,
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
    )
    cursor = ScenarioRunService._encode_progress_cursor(scenario_result_id="run-a", delta=delta)

    with pytest.raises(ValueError, match="does not belong"):
        ScenarioRunService._decode_progress_cursor(since=cursor, scenario_result_id="run-b")


def test_decode_progress_cursor_rejects_malformed_cursor() -> None:
    with pytest.raises(ValueError, match="Malformed"):
        ScenarioRunService._decode_progress_cursor(since="not-a-cursor", scenario_result_id="run-a")
