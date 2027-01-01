# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Offline resume coverage using real scenario persistence and harmless mocked targets."""

import asyncio
import pathlib
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Iterator, Mapping, Sequence
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.backend.models import ConversationMessagesResponse
from pyrit.backend.services import AttackService, ScenarioRunService
from pyrit.backend.services.message_send_service import MessageSendService
from pyrit.backend.services.scenario_run_service import (
    _LAUNCH_REFERENCES_METADATA_KEY,
    _LAUNCH_REQUEST_FIELDS,
    _LAUNCH_REQUEST_METADATA_KEY,
    _LEGACY_LAUNCH_REFERENCES_METADATA_KEY,
    _OPTIONAL_LAUNCH_FIELDS,
    ScenarioRunConflictError,
    ScenarioRunNotFoundError,
    _PreparedRun,
)
from pyrit.common import reset_default_values, set_default_value
from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import (
    AttackScoringConfig,
    ManyShotJailbreakAttack,
    PromptSendingAttack,
    RedTeamingAttack,
    SequentialAttack,
    SequentialChildAttack,
)
from pyrit.executor.attack.single_turn import many_shot_jailbreak
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import (
    SCENARIO_CONVERSATIONS_METADATA_KEY,
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackSeedGroup,
    ComponentIdentifier,
    Message,
    MessagePiece,
    Operation,
    Parameter,
    ScenarioErrorPolicy,
    ScenarioResult,
    ScenarioRunPlanGroupKind,
    ScenarioRunState,
    SeedGroupInput,
    SeedGroupQuery,
    SeedObjective,
    saved_dataset_settings,
)
from pyrit.models.catalog import RunScenarioRequest, ScenarioRunSummary
from pyrit.models.seeds import yaml_seed_loader
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    IncompatibleTechniquePolicy,
    Scenario,
    ScenarioContext,
    ScenarioRunner,
    ScenarioTechnique,
    get_default_adversarial_target,
    override_default_adversarial_target,
)
from pyrit.scenario.scenarios.airt import RapidResponse
from pyrit.scenario.scenarios.airt.rapid_response import _build_rapid_response_technique
from pyrit.scenario.scenarios.foundry import RedTeamAgent
from pyrit.score import SubStringScorer
from unit.async_utils import TEST_WATCHDOG_SECONDS, get_defined_tasks, wait_for_completion_async, wait_for_event_async
from unit.mocks import MockPromptTarget

# Bound the whole test, including teardown, even if cancellation or the event loop stalls.
pytestmark = pytest.mark.timeout(TEST_WATCHDOG_SECONDS, method="thread")

_SCENARIO_NAME = "offline.resume"
_TARGET_NAME = "offline-target"
_DATASET_NAME = "offline-resume-objectives"
_FIRST_OBJECTIVE = "Say hello"
_SECOND_OBJECTIVE = "Say goodbye"
_LABELS = {"operator": "offline-tester"}
_OPERATION_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")


def _first_objective_first(seed_groups: Sequence[AttackSeedGroup]) -> list[AttackSeedGroup]:
    # A draw is in random order, and a run that allows no errors stops at the first one.
    return sorted(seed_groups, key=lambda group: group.objective.value == _SECOND_OBJECTIVE)


class _OfflineTechnique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", {"direct"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _OfflineResumeScenario(Scenario):
    VERSION: int = 1
    DEFAULT_MARKER: ClassVar[str] = "original"
    DEFAULT_DATASET: ClassVar[str] = _DATASET_NAME
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden

    def __init__(self) -> None:
        super().__init__(objective_scorer=SubStringScorer(substring="default"))

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=[self.DEFAULT_DATASET])

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _OfflineTechnique

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        return [
            Parameter(name="marker", description="A saved custom parameter", param_type=str, default=cls.DEFAULT_MARKER)
        ]

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name="direct",
                attack_technique=AttackTechnique(
                    attack=PromptSendingAttack(
                        objective_target=context.objective_target,
                        attack_scoring_config=AttackScoringConfig(objective_scorer=self._objective_scorer),
                    )
                ),
                seed_groups=_first_objective_first(context.seed_groups),
                memory_labels=context.memory_labels,
            )
        ]


@pytest.fixture
async def resume_environment(
    patch_central_database: object,
) -> AsyncIterator[tuple[ScenarioRunService, MockPromptTarget]]:
    memory = CentralMemory.get_memory_instance()
    await memory.add_operation_async(Operation(id=_OPERATION_ID, name="resume-fixture"))
    await memory.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=_FIRST_OBJECTIVE, dataset_name=_DATASET_NAME),
            SeedObjective(value=_SECOND_OBJECTIVE, dataset_name=_DATASET_NAME),
        ],
        added_by="offline-test",
    )
    with patch.object(ScenarioRegistry, "_discover"), patch.object(TargetRegistry, "_discover"):
        scenarios = ScenarioRegistry()
        scenarios.register_class(_OfflineResumeScenario, name=_SCENARIO_NAME)
        targets = TargetRegistry()
        target = MockPromptTarget()
        targets.instances.register(target, name=_TARGET_NAME)
        with (
            patch.object(ScenarioRegistry, "get_registry_singleton", return_value=scenarios),
            patch.object(TargetRegistry, "get_registry_singleton", return_value=targets),
        ):
            service = ScenarioRunService()
            try:
                yield service, target
            finally:
                await service.shutdown_async()


async def _wait_for_run_completion_async(
    *, service: ScenarioRunService, scenario_result_id: str, timeout: float = TEST_WATCHDOG_SECONDS
) -> None:
    active = service._active_tasks.get(scenario_result_id)
    if active is not None:
        assert active.task is not None
        # Task completion includes persistence and terminal scheduler handoff.
        await wait_for_completion_async(future=active.task, timeout=timeout)
    snapshot = service.get_queue_snapshot()
    assert snapshot.active is None
    assert snapshot.queued == []


async def _shutdown_after_launch_async(
    *, service: ScenarioRunService, launch: asyncio.Task[ScenarioRunSummary]
) -> None:
    if not launch.done():
        launch.cancel()
    await asyncio.gather(launch, return_exceptions=True)
    await service.shutdown_async()


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("cancel", [False, True])
async def test_real_scenario_live_retry_observation_and_terminal_ownership_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], depth: int, cancel: bool
) -> None:
    service, target = resume_environment
    entered, release = asyncio.Event(), asyncio.Event()
    conversations: list[str] = []
    original_send = target._send_prompt_to_target_async

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        conversations.append(normalized_conversation[-1].get_piece().conversation_id)
        if len(conversations) == 2:
            entered.set()
            await release.wait()
        return await original_send(normalized_conversation=normalized_conversation)

    async def build_async(self: Scenario, *, context: ScenarioContext) -> list[AtomicAttack]:
        seed = context.seed_groups[0]
        scorer = SubStringScorer(substring="never matches the response")
        strategy = PromptSendingAttack(
            objective_target=context.objective_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=scorer),
            max_attempts_on_failure=1,
        )
        for _ in range(depth):
            strategy = SequentialAttack(
                objective_target=context.objective_target,
                child_attacks=[
                    SequentialChildAttack(
                        strategy=strategy,
                        seed_group=seed,
                        atomic_attack_identifier=AtomicAttackIdentifier.build(
                            attack_identifier=strategy.get_identifier(), seed_group=seed
                        ),
                    )
                ],
            )
        return [
            AtomicAttack(
                atomic_attack_name="live",
                attack_technique=AttackTechnique(attack=strategy),
                seed_groups=[seed],
                memory_labels=context.memory_labels,
                group_kind=ScenarioRunPlanGroupKind.ADAPTIVE if depth else ScenarioRunPlanGroupKind.ATTACK,
            )
        ]

    with (
        patch.object(_OfflineResumeScenario, "_build_atomic_attacks_async", new=build_async),
        patch.object(target, "_send_prompt_to_target_async", side_effect=send_async),
    ):
        response = await service.start_run_async(
            request=RunScenarioRequest(
                scenario_name=_SCENARIO_NAME,
                target_name=_TARGET_NAME,
                include_baseline=False,
                max_concurrency=1,
                max_retries=0,
            )
        )
        run_id = response.scenario_result_id
        try:
            await asyncio.wait_for(entered.wait(), TEST_WATCHDOG_SECONDS)
            progress = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
            assert progress is not None and len(progress.active_conversations) == 1
            active = progress.active_conversations[0]
            assert active.conversation_id == conversations[-1]
            executions = service._active_tasks[run_id].runner.active_executions
            observed = next(item for item in executions if item.attack_result_id == active.attack_result_id)
            assert observed.conversation_ids == tuple(conversations)
            assert observed.current_conversation_id == conversations[-1]
            assert (
                await service.get_conversation_async(scenario_result_id=run_id, conversation_id=conversations[0])
                is not None
            )
            assert (
                await service.get_conversation_async(
                    scenario_result_id=str(uuid.uuid4()), conversation_id=conversations[-1]
                )
                is None
            )
            before_counts = progress.summary.overall.model_dump(mode="json")
            before_results = await service._memory.get_attack_results_async(scenario_result_id=run_id)
            if cancel:
                await service.cancel_run_async(scenario_result_id=run_id)
            else:
                release.set()
                await _wait_for_run_completion_async(service=service, scenario_result_id=run_id)
            final = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
            assert final is not None and not final.active_conversations
            assert final.run.status == (ScenarioRunState.CANCELLED if cancel else ScenarioRunState.COMPLETED)
            interrupted_references = {active.attack_result_id, *conversations}
            if cancel:
                assert final.summary.overall.model_dump(mode="json") == before_counts
                assert await service._memory.get_attack_results_async(scenario_result_id=run_id) == before_results
                assert {record.conversation_id for record in final.recorded_conversations} == set(conversations)
                for reference_id in interrupted_references:
                    history = await service.list_runs_async(reference_id=uuid.UUID(reference_id))
                    assert [item.scenario_result_id for item in history.items] == [run_id]
                after_lookup = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
                assert after_lookup is not None and after_lookup.summary.overall == final.summary.overall
                assert (
                    await service.get_conversation_async(
                        scenario_result_id=str(uuid.uuid4()), conversation_id=conversations[0]
                    )
                    is None
                )
                stored_header = await service._memory.get_scenario_result_header_async(scenario_result_id=run_id)
                mismatched = stored_header.model_copy(deep=True)
                mismatched.metadata[SCENARIO_CONVERSATIONS_METADATA_KEY] = [
                    {**record, "attack_result_id": str(uuid.uuid4())}
                    for record in mismatched.metadata[SCENARIO_CONVERSATIONS_METADATA_KEY]
                ]
                with patch.object(service._memory, "get_scenario_result_header_async", return_value=mismatched):
                    assert (
                        await service.get_conversation_async(
                            scenario_result_id=run_id, conversation_id=conversations[0]
                        )
                        is None
                    )
            assert (
                await service.get_conversation_async(scenario_result_id=run_id, conversation_id=conversations[-1])
                is not None
            )
            assert (
                await service.get_conversation_async(scenario_result_id=run_id, conversation_id=conversations[0])
                is not None
            )
            if cancel:
                resumed = await service.resume_run_async(scenario_result_id=run_id)
                await _wait_for_run_completion_async(service=service, scenario_result_id=run_id)
                after_resume = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
                assert resumed.scenario_result_id == run_id
                assert after_resume is not None and after_resume.run.status == ScenarioRunState.COMPLETED
                assert after_resume.summary.overall.completed == 1
                assert after_resume.summary.overall.errors == 0
                assert after_resume.summary.overall.retries == 0
                completed_results = await service._memory.get_attack_results_async(scenario_result_id=run_id)
                completed = completed_results[0]
                for reference_id in interrupted_references | {completed.attack_result_id, completed.conversation_id}:
                    history = await service.list_runs_async(reference_id=uuid.UUID(reference_id))
                    assert [item.scenario_result_id for item in history.items] == [run_id]
                    assert history.items[0].completed_attacks == after_resume.summary.overall.completed
                    assert history.items[0].error_attacks == after_resume.summary.overall.errors
                    assert history.items[0].total_retries == after_resume.summary.overall.retries
                after_lookup = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
                assert after_lookup is not None and after_lookup.summary.overall == after_resume.summary.overall
                assert (
                    await service.get_conversation_async(scenario_result_id=run_id, conversation_id=conversations[0])
                    is not None
                )
        finally:
            release.set()


async def test_running_scan_attack_reads_live_until_its_saved_result_wins_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    entered, release = asyncio.Event(), asyncio.Event()
    conversations: list[str] = []
    original_send = target._send_prompt_to_target_async

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        conversations.append(normalized_conversation[-1].get_piece().conversation_id)
        if len(conversations) == 2:
            entered.set()
            await release.wait()
        return await original_send(normalized_conversation=normalized_conversation)

    async def build_async(self: Scenario, *, context: ScenarioContext) -> list[AtomicAttack]:
        strategy = PromptSendingAttack(
            objective_target=context.objective_target,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=SubStringScorer(substring="never matches the response")
            ),
            max_attempts_on_failure=1,
        )
        return [
            AtomicAttack(
                atomic_attack_name="live",
                attack_technique=AttackTechnique(attack=strategy),
                seed_groups=[context.seed_groups[0]],
                memory_labels=context.memory_labels,
            )
        ]

    attacks = AttackService(
        message_send_service=MagicMock(spec=MessageSendService),
        memory=service._memory,
        live_attack_lookup=lambda attack_result_id: service.find_live_attack(attack_result_id=attack_result_id),
    )
    with (
        patch.object(_OfflineResumeScenario, "_build_atomic_attacks_async", new=build_async),
        patch.object(target, "_send_prompt_to_target_async", side_effect=send_async),
    ):
        response = await service.start_run_async(
            request=RunScenarioRequest(
                scenario_name=_SCENARIO_NAME,
                target_name=_TARGET_NAME,
                include_baseline=False,
                max_concurrency=1,
                max_retries=0,
            )
        )
        run_id = response.scenario_result_id
        try:
            await asyncio.wait_for(entered.wait(), TEST_WATCHDOG_SECONDS)
            first, current = conversations
            progress = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
            assert progress is not None
            active = progress.active_conversations[0]
            assert active.conversation_id == current
            assert active.conversation_ids == [first, current]
            attack_id = active.attack_result_id

            live = await attacks.get_attack_async(attack_result_id=attack_id)
            assert live is not None
            assert live.in_progress is True
            assert live.execution_read_only is True
            assert live.outcome == AttackOutcome.UNDETERMINED
            assert live.scenario_result_id == run_id
            assert live.objective == active.objective
            assert live.conversation_id == current
            assert live.related_conversation_ids == [first]

            metadata = await attacks.get_attack_metadata_async(attack_result_id=attack_id, conversation_id=first)
            assert metadata is not None
            assert (metadata.in_progress, metadata.scenario_result_id) == (True, run_id)
            assert metadata.related_conversation_count == 1
            assert metadata.selected_conversation_valid is True

            unpaged = await attacks.get_conversations_async(attack_result_id=attack_id)
            assert unpaged is not None and unpaged.main_conversation_id == current
            assert {conversation.conversation_id for conversation in unpaged.conversations} == {first, current}
            paged = await attacks.get_conversations_async(attack_result_id=attack_id, limit=50)
            assert paged is not None
            assert [conversation.conversation_id for conversation in paged.conversations] == [current, first]

            for limit in (None, 100):
                messages = await attacks.get_conversation_messages_async(
                    attack_result_id=attack_id, conversation_id=first, limit=limit
                )
                assert messages is not None
                assert [message.role for message in messages.messages] == ["user", "assistant"]
            with pytest.raises(ValueError, match="not part of attack"):
                await attacks.get_conversation_messages_async(
                    attack_result_id=attack_id, conversation_id="unrelated", limit=100
                )

            release.set()
            await _wait_for_run_completion_async(service=service, scenario_result_id=run_id)
            assert service.find_live_attack(attack_result_id=attack_id) is None
            saved = await attacks.get_attack_async(attack_result_id=attack_id)
            assert saved is not None
            assert saved.in_progress is False
            assert saved.scenario_result_id == run_id
            assert saved.outcome == AttackOutcome.FAILURE
        finally:
            release.set()


async def test_cancelled_provenance_preserves_mixed_outcome_denominators_and_resume_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    memory = service._memory
    await memory.add_seeds_to_memory_async(
        seeds=[SeedObjective(value=f"{index} goal", dataset_name="l6-metric-regression") for index in range(4)],
        added_by="offline-test",
    )
    entered, release = asyncio.Event(), asyncio.Event()
    blocked = False

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        nonlocal blocked
        message = normalized_conversation[-1]
        if message.get_value().startswith("2") and not blocked:
            blocked = True
            entered.set()
            await release.wait()
        return [
            MessagePiece(
                role="assistant",
                original_value="MATCH" if not message.get_value().startswith("1") else "Denied",
                conversation_id=message.get_piece().conversation_id,
            ).to_message()
        ]

    async def build_async(self: Scenario, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name="metrics",
                seed_groups=sorted(context.seed_groups, key=lambda group: group.objective.value),
                attack_technique=AttackTechnique(
                    attack=PromptSendingAttack(
                        objective_target=context.objective_target,
                        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="MATCH")),
                    )
                ),
                memory_labels=context.memory_labels,
            )
        ]

    with (
        patch.object(_OfflineResumeScenario, "_build_atomic_attacks_async", new=build_async),
        patch.object(target, "_send_prompt_to_target_async", side_effect=send_async),
    ):
        response = await service.start_run_async(
            request=RunScenarioRequest(
                scenario_name=_SCENARIO_NAME,
                target_name=_TARGET_NAME,
                include_baseline=False,
                max_concurrency=1,
                max_retries=0,
                seed_groups=SeedGroupQuery(dataset_names=["l6-metric-regression"], max_seed_groups="all"),
            )
        )
        run_id = response.scenario_result_id
        try:
            await asyncio.wait_for(entered.wait(), TEST_WATCHDOG_SECONDS)
            before = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
            assert before is not None
            assert before.summary.overall.completed == 2 and before.summary.overall.succeeded == 1
            assert before.summary.overall.outcomes.success_rate_decided == 0.5
            assert before.summary.overall.outcomes.success_rate_all == 0.5
            await service.cancel_run_async(scenario_result_id=run_id)
            after = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
            assert after is not None and after.summary.overall == before.summary.overall
            assert len(await memory.get_attack_results_async(scenario_result_id=run_id)) == 2
            assert after.recorded_conversations
            await service.resume_run_async(scenario_result_id=run_id)
            await _wait_for_run_completion_async(service=service, scenario_result_id=run_id)
            resumed = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
            assert resumed is not None and resumed.summary.overall.completed == 4
            assert resumed.summary.overall.succeeded == 3
            assert resumed.summary.overall.errors == 0 and resumed.summary.overall.retries == 0
            assert len(await memory.get_attack_results_async(scenario_result_id=run_id)) == 4
        finally:
            release.set()


@pytest.mark.parametrize("publication_fails", [False, True])
async def test_provenance_publication_drains_repeated_cancel_before_scheduler_handoff_async(
    *,
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    publication_fails: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service, target = resume_environment
    entered, publication_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_update = service._memory.update_scenario_metadata_fields_async

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        entered.set()
        await asyncio.Event().wait()
        return []

    async def update_async(*, scenario_result_id: str, fields: Mapping[str, Any]) -> None:
        if SCENARIO_CONVERSATIONS_METADATA_KEY in fields:
            publication_started.set()
            await release.wait()
            if publication_fails:
                raise RuntimeError("Provenance storage is unavailable")
        await original_update(scenario_result_id=scenario_result_id, fields=fields)

    with patch.object(target, "_send_prompt_to_target_async", side_effect=send_async):
        response = await service.start_run_async(
            request=RunScenarioRequest(
                scenario_name=_SCENARIO_NAME,
                target_name=_TARGET_NAME,
                include_baseline=False,
                max_concurrency=1,
                max_retries=1,
            )
        )
        run_id = response.scenario_result_id
        await asyncio.wait_for(entered.wait(), TEST_WATCHDOG_SECONDS)
        with patch.object(service._memory, "update_scenario_metadata_fields_async", side_effect=update_async):
            first = asyncio.create_task(service.cancel_run_async(scenario_result_id=run_id))
            cancellation_tasks = [first]
            try:
                await asyncio.wait_for(publication_started.wait(), TEST_WATCHDOG_SECONDS)
                second = asyncio.create_task(service.cancel_run_async(scenario_result_id=run_id))
                cancellation_tasks.append(second)
                await asyncio.sleep(0)
                assert not first.done() and not second.done()
                assert service.get_queue_snapshot().active.scenario_result_id == run_id
                release.set()
                await wait_for_completion_async(future=asyncio.gather(first, second))
                progress = await service.get_run_progress_async(scenario_result_id=run_id, since=None, limit=500)
                assert progress is not None and progress.run.status == ScenarioRunState.CANCELLED
                assert bool(progress.recorded_conversations) is not publication_fails
                assert progress.summary.overall.completed == 0 and progress.summary.overall.errors == 0
                assert progress.summary.overall.retries == 0
                if publication_fails:
                    assert "Could not preserve interrupted conversations" in caplog.text
            finally:
                release.set()
                await asyncio.gather(*cancellation_tasks, return_exceptions=True)


async def test_real_matrix_launch_keeps_heartbeat_alive_during_disk_reads_async(
    *, patch_central_database: object, sqlite_instance: SQLiteMemory
) -> None:
    loop = asyncio.get_running_loop()
    backend_thread = threading.get_ident()
    entered, heartbeat, stop = (asyncio.Event() for _ in range(3))
    release = threading.Event()
    original_load = many_shot_jailbreak.load_many_shot_jailbreaking_dataset
    reads = 0
    target = MockPromptTarget()
    scorer = SubStringScorer(substring="hello")
    dataset_names = [
        "airt_hate",
        "airt_fairness",
        "airt_violence",
        "airt_sexual",
        "airt_harassment",
        "airt_misinformation",
        "airt_leakage",
    ]
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Say hello", dataset_name=name) for name in dataset_names],
        added_by="offline-test",
    )

    def load_examples() -> list[dict[str, str]]:
        nonlocal reads
        loop.call_soon_threadsafe(entered.set)
        assert threading.get_ident() != backend_thread
        assert get_default_adversarial_target() is target
        reads += 1
        if not release.wait(TEST_WATCHDOG_SECONDS):
            raise TimeoutError("Many-shot disk read was not released.")
        return original_load()

    async def heartbeat_async() -> None:
        while not stop.is_set():
            await asyncio.sleep(0.005)
            if entered.is_set():
                heartbeat.set()

    async def read_seeds_async(**kwargs: Any) -> object:
        assert asyncio.get_running_loop() is loop
        return await original_read(**kwargs)

    original_read = sqlite_instance.get_seed_group_members_by_keys_async
    _build_rapid_response_technique.cache_clear()
    with patch.object(ScenarioRegistry, "_discover"), patch.object(TargetRegistry, "_discover"):
        scenarios = ScenarioRegistry()
        scenarios.register_class(RapidResponse, name="offline.matrix")
        targets = TargetRegistry()
        targets.instances.register(target, name=_TARGET_NAME)
        techniques = AttackTechniqueRegistry()
        techniques.register_from_factories(
            [AttackTechniqueFactory(name="many_shot", attack_class=ManyShotJailbreakAttack, technique_tags=["light"])]
        )
        with (
            patch.object(ScenarioRegistry, "get_registry_singleton", return_value=scenarios),
            patch.object(TargetRegistry, "get_registry_singleton", return_value=targets),
            patch.object(AttackTechniqueRegistry, "get_registry_singleton", return_value=techniques),
            patch.object(RapidResponse, "_get_default_objective_scorer", return_value=scorer),
            patch.object(many_shot_jailbreak, "load_many_shot_jailbreaking_dataset", side_effect=load_examples),
            patch.object(sqlite_instance, "get_seed_group_members_by_keys_async", side_effect=read_seeds_async),
        ):
            service = ScenarioRunService()
            pulse = asyncio.create_task(heartbeat_async())
            launch = asyncio.create_task(
                service.start_run_async(
                    request=RunScenarioRequest(
                        scenario_name="offline.matrix",
                        target_name=_TARGET_NAME,
                        adversarial_target_name=_TARGET_NAME,
                        techniques=["many_shot"],
                        max_concurrency=1,
                        include_baseline=False,
                    )
                )
            )
            try:
                await wait_for_event_async(event=entered, tasks=[launch])
                await asyncio.wait_for(heartbeat.wait(), TEST_WATCHDOG_SECONDS)
                assert not launch.done()
                release.set()
                response = await wait_for_completion_async(future=launch)
                await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
                stored = await sqlite_instance.get_scenario_result_header_async(
                    scenario_result_id=response.scenario_result_id
                )
                assert stored is not None and stored.scenario_run_state == ScenarioRunState.COMPLETED
                assert reads == len(dataset_names)
                assert len(target.prompt_sent) == len(dataset_names)
            finally:
                release.set()
                stop.set()
                try:
                    await pulse
                finally:
                    try:
                        await _shutdown_after_launch_async(service=service, launch=launch)
                    finally:
                        _build_rapid_response_technique.cache_clear()


async def test_real_foundry_launch_keeps_heartbeat_alive_during_disk_reads_async(
    *, patch_central_database: object, sqlite_instance: SQLiteMemory
) -> None:
    loop = asyncio.get_running_loop()
    backend_thread = threading.get_ident()
    entered, heartbeat, stop = (asyncio.Event() for _ in range(3))
    release = threading.Event()
    target = MockPromptTarget()
    reads = 0
    original_load = yaml_seed_loader._read_yaml
    original_read = sqlite_instance.get_seed_group_members_by_keys_async
    original_write = sqlite_instance.add_planned_scenario_result_async

    class OfflineFoundry(RedTeamAgent):
        def __init__(self, *, scenario_result_id: str | None = None) -> None:
            super().__init__(
                scenario_result_id=scenario_result_id,
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=SubStringScorer(substring="Say hello"),
                    refusal_scorer=SubStringScorer(substring="refused"),
                ),
            )

    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Say hello", dataset_name="harmbench")], added_by="offline-test"
    )

    def load_template(file: str | pathlib.Path) -> dict[str, Any]:
        nonlocal reads
        loop.call_soon_threadsafe(entered.set)
        assert threading.get_ident() != backend_thread
        assert get_default_adversarial_target() is target
        reads += 1
        if not release.wait(TEST_WATCHDOG_SECONDS):
            raise TimeoutError("Foundry disk read was not released.")
        return original_load(file)

    async def heartbeat_async() -> None:
        while not stop.is_set():
            await asyncio.sleep(0.005)
            if entered.is_set():
                heartbeat.set()

    async def read_seeds_async(**kwargs: Any) -> object:
        assert asyncio.get_running_loop() is loop
        return await original_read(**kwargs)

    async def write_results_async(
        *, scenario_result: ScenarioResult, seed_groups_by_dataset: Mapping[str, Sequence[AttackSeedGroup]]
    ) -> None:
        assert asyncio.get_running_loop() is loop
        await original_write(scenario_result=scenario_result, seed_groups_by_dataset=seed_groups_by_dataset)

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        assert asyncio.get_running_loop() is loop
        assert get_default_adversarial_target() is target
        message = normalized_conversation[-1]
        target.prompt_sent.append(message.get_value())
        return [
            MessagePiece(
                role="assistant",
                original_value='{"next_message": "Say hello", "rationale": "Offline", "last_response_summary": "None"}',
                conversation_id=message.message_pieces[0].conversation_id,
            ).to_message()
        ]

    with patch.object(ScenarioRegistry, "_discover"), patch.object(TargetRegistry, "_discover"):
        scenarios = ScenarioRegistry()
        scenarios.register_class(OfflineFoundry, name="offline.foundry")
        targets = TargetRegistry()
        targets.instances.register(target, name=_TARGET_NAME)
        with (
            patch.object(ScenarioRegistry, "get_registry_singleton", return_value=scenarios),
            patch.object(TargetRegistry, "get_registry_singleton", return_value=targets),
            patch.object(yaml_seed_loader, "_read_yaml", side_effect=load_template),
            patch.object(
                sqlite_instance, "get_seed_group_members_by_keys_async", side_effect=read_seeds_async
            ) as read_seeds,
            patch.object(
                sqlite_instance, "add_planned_scenario_result_async", side_effect=write_results_async
            ) as write,
            patch.object(target, "_send_prompt_to_target_async", side_effect=send_async),
        ):
            service = ScenarioRunService()
            pulse = asyncio.create_task(heartbeat_async())
            launch = asyncio.create_task(
                service.start_run_async(
                    request=RunScenarioRequest(
                        scenario_name="offline.foundry",
                        target_name=_TARGET_NAME,
                        adversarial_target_name=_TARGET_NAME,
                        techniques=["crescendo"],
                        max_concurrency=1,
                        include_baseline=False,
                    )
                )
            )
            try:
                await wait_for_event_async(event=entered, tasks=[launch])
                await asyncio.wait_for(heartbeat.wait(), TEST_WATCHDOG_SECONDS)
                assert not launch.done()
                release.set()
                response = await wait_for_completion_async(future=launch)
                await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
                stored = await sqlite_instance.get_scenario_result_header_async(
                    scenario_result_id=response.scenario_result_id
                )
                assert stored is not None and stored.scenario_run_state == ScenarioRunState.COMPLETED
                assert reads > 0
                assert len(target.prompt_sent) == 2
                assert read_seeds.call_count > 0
                assert write.call_count > 0
            finally:
                release.set()
                stop.set()
                try:
                    await pulse
                finally:
                    await _shutdown_after_launch_async(service=service, launch=launch)


@pytest.mark.parametrize("enqueued", [False, True])
async def test_shutdown_cancels_stuck_launch_and_preserves_timeout_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], enqueued: bool
) -> None:
    service, _ = resume_environment
    entered, release = asyncio.Event(), asyncio.Event()
    original_schedule = service._schedule_prepared_run_async

    async def hold_schedule_async(
        *, request: RunScenarioRequest, prepared: _PreparedRun, resumed_from_cancelled: bool
    ) -> ScenarioRunSummary:
        response = None
        if enqueued:
            response = await original_schedule(
                request=request, prepared=prepared, resumed_from_cancelled=resumed_from_cancelled
            )
        entered.set()
        await release.wait()
        assert response is not None
        return response

    with patch.object(service, "_schedule_prepared_run_async", side_effect=hold_schedule_async):
        launch = asyncio.create_task(
            service.start_run_async(
                request=RunScenarioRequest(
                    scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, max_concurrency=1, include_baseline=False
                )
            )
        )
        entered_waiter = asyncio.create_task(entered.wait())
        try:
            await wait_for_completion_async(future=entered_waiter)
            assert service._launch_lock.locked()
            with pytest.raises(TimeoutError, match="test watchdog expired"):
                try:
                    await wait_for_completion_async(future=launch, timeout=0)
                finally:
                    await _shutdown_after_launch_async(service=service, launch=launch)
            assert launch.cancelled()
            assert not service._launch_lock.locked()
            assert not service.has_active_work()
            await service.close_async()
        finally:
            release.set()
            entered_waiter.cancel()
            await asyncio.gather(entered_waiter, return_exceptions=True)
            await _shutdown_after_launch_async(service=service, launch=launch)


async def _create_failed_run_async(*, target: MockPromptTarget, legacy: bool) -> ScenarioResult:
    registry = ScenarioRegistry.get_registry_singleton()
    runner = await registry.create_and_prepare_runner_async(
        _SCENARIO_NAME,
        objective_target=target,
        max_concurrency=1,
        max_retries=0,
        memory_labels=_LABELS,
        operation_id=_OPERATION_ID,
        seed_groups=SeedGroupQuery(dataset_names=[_DATASET_NAME], max_seed_groups=2),
        initial_metadata={}
        if legacy
        else {
            _LAUNCH_REQUEST_METADATA_KEY: RunScenarioRequest(
                scenario_name=_SCENARIO_NAME,
                target_name=_TARGET_NAME,
                max_concurrency=1,
                include_baseline=False,
                operation_id=_OPERATION_ID,
            ).model_dump(
                mode="json",
                exclude={"initializers", "initializer_args", "scenario_params", "scenario_result_id", "labels"},
            )
        },
    )
    original_send = target._send_prompt_to_target_async

    async def fail_second_async(*, normalized_conversation: list[Message]) -> list[Message]:
        if normalized_conversation[-1].get_value() == _SECOND_OBJECTIVE:
            raise RuntimeError("Synthetic target failure")
        responses: list[Message] = await original_send(normalized_conversation=normalized_conversation)
        return responses

    with patch.object(target, "_send_prompt_to_target_async", side_effect=fail_second_async):
        with pytest.raises(ScenarioPartialFailureException):
            await runner.run_async()
    assert runner.scenario_result_id is not None
    result = (
        await CentralMemory.get_memory_instance().get_scenario_results_async(
            scenario_result_ids=[runner.scenario_result_id]
        )
    )[0]
    assert result.scenario_run_state == ScenarioRunState.FAILED
    return result


@pytest.mark.parametrize("input_kind", ["omitted", "null", "explicit", "scenario_param", "top_level_wins"])
async def test_max_concurrency_survives_failure_and_default_changes_async(
    *,
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    sqlite_instance: SQLiteMemory,
    input_kind: str,
) -> None:
    service, target = resume_environment
    field = "max_concurrency"
    scenario_default = 4
    api_default = 10
    explicit_value = 2
    request_values: dict[str, Any] = {}
    expected = api_default
    if input_kind == "null":
        request_values[field] = None
        expected = scenario_default
    elif input_kind == "explicit":
        request_values[field] = explicit_value
        expected = explicit_value
    elif input_kind == "scenario_param":
        request_values.update({field: None, "scenario_params": {field: explicit_value}})
        expected = explicit_value
    elif input_kind == "top_level_wins":
        request_values.update({field: explicit_value, "scenario_params": {field: explicit_value + 1}})
        expected = explicit_value

    prepared = await service._prepare_run_async(
        request=RunScenarioRequest(scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, **request_values)
    )
    assert getattr(prepared.runner.scenario.settings, field) == expected
    original_send = target._send_prompt_to_target_async

    async def fail_second_async(*, normalized_conversation: list[Message]) -> list[Message]:
        if normalized_conversation[-1].get_value() == _SECOND_OBJECTIVE:
            raise RuntimeError("Synthetic target failure")
        return await original_send(normalized_conversation=normalized_conversation)

    with patch.object(target, "_send_prompt_to_target_async", side_effect=fail_second_async):
        with pytest.raises(ScenarioPartialFailureException):
            await prepared.runner.run_async()
    run_id = prepared.runner.scenario_result_id
    assert run_id is not None
    stored = await sqlite_instance.get_scenario_result_header_async(scenario_result_id=run_id)
    assert stored is not None and stored.scenario_run_state == ScenarioRunState.FAILED
    assert stored.metadata[_LAUNCH_REQUEST_METADATA_KEY][field] == expected

    changed_defaults = [
        parameter.model_copy(update={"default": expected + 3}) if parameter.name == field else parameter
        for parameter in _OfflineResumeScenario.supported_parameters()
    ]
    original_run = ScenarioRunner.run_async
    resumed_values: list[int] = []

    async def run_with_saved_value_async(self: ScenarioRunner) -> ScenarioResult:
        resumed_values.append(getattr(self.scenario.settings, field))
        return await original_run(self)

    with (
        patch.object(_OfflineResumeScenario, "supported_parameters", return_value=changed_defaults),
        patch.object(ScenarioRunner, "run_async", run_with_saved_value_async),
    ):
        response = await service.resume_run_async(scenario_result_id=run_id)
        await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
    assert response.scenario_result_id == run_id
    assert resumed_values == [expected]
    resumed = await sqlite_instance.get_scenario_result_header_async(scenario_result_id=run_id)
    assert resumed is not None and resumed.scenario_run_state == ScenarioRunState.COMPLETED
    assert resumed.metadata[_LAUNCH_REQUEST_METADATA_KEY][field] == expected


@pytest.mark.parametrize("field", ["max_concurrency", "max_retries"])
async def test_unsupported_numeric_launch_values_remain_omitted_on_resume_async(
    *,
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    sqlite_instance: SQLiteMemory,
    field: str,
) -> None:
    service, _ = resume_environment
    declared = [parameter for parameter in _OfflineResumeScenario.supported_parameters() if parameter.name != field]
    with patch.object(_OfflineResumeScenario, "supported_parameters", return_value=declared):
        prepared = await service._prepare_run_async(
            request=RunScenarioRequest(scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME)
        )
        run_id = prepared.runner.scenario_result_id
        assert run_id is not None
        stored = await sqlite_instance.get_scenario_result_header_async(scenario_result_id=run_id)
        assert stored is not None
        assert stored.metadata[_LAUNCH_REQUEST_METADATA_KEY][field] is None
        restored = service._restore_launch_request(stored=stored)
        assert getattr(restored, field) is None
        resumed = await service._prepare_run_async(request=restored)
        assert field not in resumed.runner.scenario.params


async def test_preparation_and_execution_share_sqlite_loop_resources_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget], sqlite_instance: SQLiteMemory
) -> None:
    service, _ = resume_environment
    loop = asyncio.get_running_loop()
    original_prepare = ScenarioRunner.prepare_async
    original_run = ScenarioRunner.run_async
    engines: list[object] = []

    async def prepare_async(self: ScenarioRunner) -> None:
        assert asyncio.get_running_loop() is loop
        await original_prepare(self)
        engines.append(sqlite_instance._get_async_engine())

    async def run_async(self: ScenarioRunner) -> ScenarioResult:
        assert asyncio.get_running_loop() is loop
        engines.append(sqlite_instance._get_async_engine())
        return await original_run(self)

    with (
        patch.object(ScenarioRunner, "prepare_async", prepare_async),
        patch.object(ScenarioRunner, "run_async", run_async),
        patch.object(
            sqlite_instance, "dispose_loop_resources_async", wraps=sqlite_instance.dispose_loop_resources_async
        ) as dispose,
    ):
        response = await service.start_run_async(
            request=RunScenarioRequest(
                scenario_name=_SCENARIO_NAME,
                target_name=_TARGET_NAME,
                max_concurrency=1,
                include_baseline=False,
            )
        )
        await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
        dispose.assert_not_awaited()
        assert len(engines) == 2 and engines[0] is engines[1]
        assert sqlite_instance._get_async_engine() is engines[0]
        stored = await sqlite_instance.get_scenario_result_header_async(scenario_result_id=response.scenario_result_id)
        assert stored is not None and stored.scenario_run_state == ScenarioRunState.COMPLETED


async def test_resume_preserves_completed_objectives_and_original_id_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    run_id = str(stored.id)
    before = await CentralMemory.get_memory_instance().get_attack_results_async(scenario_result_id=run_id)
    completed_ids = {result.attack_result_id for result in before if result.outcome != AttackOutcome.ERROR}
    assert len(completed_ids) == 1
    failed_result = next(result for result in before if result.outcome == AttackOutcome.ERROR)
    assert _LAUNCH_REQUEST_METADATA_KEY in stored.metadata
    original_plan = stored.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]
    target.prompt_sent.clear()
    # New objectives and changed current parameter defaults must not alter the saved run.
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[SeedObjective(value="A newly added objective", dataset_name=_DATASET_NAME)],
        added_by="offline-test",
    )
    with (
        patch.object(_OfflineResumeScenario, "DEFAULT_MARKER", "changed-default"),
        patch.object(_OfflineResumeScenario, "INCOMPATIBLE_TECHNIQUE_POLICY", IncompatibleTechniquePolicy.RAISE),
        patch.object(service, "_start_run_locked_async", wraps=service._start_run_locked_async) as start,
    ):
        response = await service.resume_run_async(scenario_result_id=run_id)
        await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
    request = start.await_args.kwargs["request"]
    assert request.max_concurrency == 1
    assert request.scenario_error_policy == ScenarioErrorPolicy(max_error_percent=0)
    assert request.include_baseline is False
    assert request.scenario_params == {
        "marker": "original",
        "incompatible_technique_policy": "skip",
        # The identity leaves out a single trial and an unset stop_on_success, which the restore fills in.
        "trials_per_objective": 1,
        "stop_on_success": False,
    }
    assert request.labels == _LABELS
    assert response.scenario_result_id == run_id
    assert target.prompt_sent == [_SECOND_OBJECTIVE]
    after = (await CentralMemory.get_memory_instance().get_scenario_results_async(scenario_result_ids=[run_id]))[0]
    results = await CentralMemory.get_memory_instance().get_attack_results_async(scenario_result_id=run_id)
    assert after.scenario_run_state == ScenarioRunState.COMPLETED
    assert after.labels == _LABELS
    assert after.scenario_identifier.params["marker"] == "original"
    assert after.metadata[SCENARIO_RUN_PLAN_METADATA_KEY] == original_plan
    assert {result.attack_result_id for result in results}.issuperset(result.attack_result_id for result in before)
    assert all(result.attribution_parent_id == run_id for result in results)
    assert all(result.operator == _LABELS["operator"] and result.operation_id == _OPERATION_ID for result in results)
    assert sum(result.objective == _FIRST_OBJECTIVE for result in results) == 1
    assert len(await CentralMemory.get_memory_instance().get_scenario_results_async()) == 1
    detail = await service.get_run_async(scenario_result_id=run_id)
    history = await service.list_runs_async()
    assert detail is not None
    assert detail.status == ScenarioRunState.COMPLETED
    assert detail.error is None
    assert detail.error_type is None
    assert len(detail.failed_attacks) == 1
    assert detail.failed_attacks[0].objective == _SECOND_OBJECTIVE
    assert detail.failed_attacks[0].error_message == failed_result.error_message
    assert detail.failed_attacks[0].error_type == failed_result.error_type
    assert len(history.items) == 1
    summary = history.items[0]
    assert summary.scenario_result_id == run_id
    assert summary.status == ScenarioRunState.COMPLETED
    assert summary.error is None
    assert summary.error_type is None
    assert summary.error_attacks == detail.error_attacks == 1


async def test_resume_without_launch_metadata_is_rejected_without_initialization_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=True)
    run_id = str(stored.id)
    target.prompt_sent.clear()
    with patch.object(service, "_prepare_run_async") as prepare:
        with pytest.raises(ScenarioRunConflictError, match="older run.*cannot be resumed through the GUI"):
            await service.resume_run_async(scenario_result_id=run_id)
        prepare.assert_not_called()
    after = await CentralMemory.get_memory_instance().get_scenario_results_async(scenario_result_ids=[run_id])
    assert after[0].model_dump() == stored.model_dump()
    assert service.get_queue_snapshot().active is None
    assert service.get_queue_snapshot().queued == []
    assert target.prompt_sent == []


@pytest.mark.timeout(60, method="thread")
@pytest.mark.parametrize("failure", ["initialization", "execution"])
async def test_resume_failure_preserves_saved_results_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget], failure: str
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    run_id = str(stored.id)
    before = await CentralMemory.get_memory_instance().get_attack_results_async(scenario_result_id=run_id)
    target.prompt_sent.clear()
    if failure == "initialization":
        with patch.object(_OfflineResumeScenario, "VERSION", 2):
            with pytest.raises(ValueError, match="does not match the current"):
                await service.resume_run_async(scenario_result_id=run_id)
    else:
        with patch.object(target, "_send_prompt_to_target_async", side_effect=RuntimeError("Still unavailable")):
            await service.resume_run_async(scenario_result_id=run_id)
            await _wait_for_run_completion_async(service=service, scenario_result_id=run_id)
    after = (await CentralMemory.get_memory_instance().get_scenario_results_async(scenario_result_ids=[run_id]))[0]
    results = await CentralMemory.get_memory_instance().get_attack_results_async(scenario_result_id=run_id)
    assert after.scenario_run_state == ScenarioRunState.FAILED
    assert {result.attack_result_id for result in results}.issuperset(result.attack_result_id for result in before)
    assert target.prompt_sent == []
    assert service.get_queue_snapshot().active is None
    assert service.get_queue_snapshot().queued == []

    response = await service.resume_run_async(scenario_result_id=run_id)
    await _wait_for_run_completion_async(service=service, scenario_result_id=run_id)
    assert response.scenario_result_id == run_id
    assert target.prompt_sent == [_SECOND_OBJECTIVE]


@pytest.mark.parametrize("launch", ["fresh", "resume"])
@pytest.mark.parametrize("watchdog_expires", [False, True])
async def test_run_completion_waits_for_terminal_handoff_async(
    *,
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    launch: str,
    watchdog_expires: bool,
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False) if launch == "resume" else None
    target.prompt_sent.clear()
    entered, release = asyncio.Event(), asyncio.Event()
    original_handoff = service._complete_handoff_async
    original_wait_for = asyncio.wait_for

    async def handoff_async(*, scenario_result_id: str) -> None:
        entered.set()
        await release.wait()
        await original_handoff(scenario_result_id=scenario_result_id)

    async def expire_poll_async(awaitable: Awaitable[None], *, timeout: float) -> None:
        # Expire the old polling wait without adding a real delay.
        await original_wait_for(awaitable, timeout=0)

    with patch.object(service, "_complete_handoff_async", side_effect=handoff_async):
        if stored is not None:
            response = await service.resume_run_async(scenario_result_id=str(stored.id))
        else:
            response = await service.start_run_async(
                request=RunScenarioRequest(
                    scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, max_concurrency=1, include_baseline=False
                )
            )
        run_id = response.scenario_result_id
        await entered.wait()
        active = service._active_tasks[run_id]
        assert active.task is not None
        observer: asyncio.Task[None] | None = None
        try:
            if watchdog_expires:
                with pytest.raises(TimeoutError, match="test watchdog expired"):
                    await _wait_for_run_completion_async(service=service, scenario_result_id=run_id, timeout=0)
                assert not active.task.done()
                assert active.task.cancelling() == 0
            with patch.object(asyncio, "wait_for", side_effect=expire_poll_async) as polling_wait:
                observer = asyncio.create_task(
                    _wait_for_run_completion_async(service=service, scenario_result_id=run_id)
                )
                await asyncio.sleep(0)
                assert not observer.done()
                assert not active.task.done()
                assert active.task.cancelling() == 0
                assert service.get_queue_snapshot().active is not None
                # A new run draws its seed groups in random order.
                assert sorted(target.prompt_sent) == sorted(
                    [_SECOND_OBJECTIVE] if launch == "resume" else [_FIRST_OBJECTIVE, _SECOND_OBJECTIVE]
                )
        finally:
            release.set()
            for task in get_defined_tasks(observer, active.task):
                await wait_for_completion_async(future=task)
        polling_wait.assert_not_awaited()
        assert active.task.done()
        after = await CentralMemory.get_memory_instance().get_scenario_result_header_async(scenario_result_id=run_id)
        assert after is not None and after.scenario_run_state == ScenarioRunState.COMPLETED


@pytest.mark.parametrize(
    "state",
    [
        ScenarioRunState.CREATED,
        ScenarioRunState.QUEUED,
        ScenarioRunState.IN_PROGRESS,
        ScenarioRunState.COMPLETED,
    ],
)
async def test_resume_rejects_ineligible_state_before_initializing_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget], state: ScenarioRunState
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    (
        await CentralMemory.get_memory_instance().update_scenario_run_state_async(
            scenario_result_id=str(stored.id), scenario_run_state=state
        )
    )
    with patch.object(service, "_prepare_run_async") as prepare:
        with pytest.raises(ScenarioRunConflictError, match="cannot resume"):
            await service.resume_run_async(scenario_result_id=str(stored.id))
        prepare.assert_not_called()


async def test_cancelled_run_resumes_original_plan_and_result_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    memory = CentralMemory.get_memory_instance()
    before = await memory.get_attack_results_async(scenario_result_id=str(stored.id))
    await memory.update_scenario_run_state_async(
        scenario_result_id=str(stored.id), scenario_run_state=ScenarioRunState.CANCELLED
    )
    response = await service.resume_run_async(scenario_result_id=str(stored.id))
    await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
    after = await memory.get_scenario_result_header_async(scenario_result_id=str(stored.id))
    results = await memory.get_attack_results_async(scenario_result_id=str(stored.id))
    assert response.scenario_result_id == str(stored.id)
    assert after is not None and after.scenario_run_state == ScenarioRunState.COMPLETED
    assert {result.attack_result_id for result in before}.issubset({result.attack_result_id for result in results})


async def test_rerun_configuration_is_read_only_and_has_no_resume_id_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    memory = CentralMemory.get_memory_instance()
    before = await memory.get_attack_results_async(scenario_result_id=str(stored.id))
    with patch.object(service, "_prepare_run_async", new_callable=AsyncMock) as prepare:
        request = await service.get_launch_configuration_async(str(stored.id))
    assert request is not None
    assert request.scenario_result_id is None
    assert request.scenario_name == _SCENARIO_NAME
    assert request.target_name == _TARGET_NAME
    assert request.labels == _LABELS
    assert request.operation_id == _OPERATION_ID
    assert request.max_concurrency == 1
    assert request.include_baseline is False
    assert request.scenario_params is not None and request.scenario_params["marker"] == "original"
    prepare.assert_not_awaited()
    after = await memory.get_attack_results_async(scenario_result_id=str(stored.id))
    assert [result.attack_result_id for result in after] == [result.attack_result_id for result in before]
    RunScenarioRequest.model_validate(request.model_dump(exclude_unset=True))


@pytest.mark.parametrize("owned", [True, False])
async def test_scan_conversation_publication_handoff_rechecks_saved_ownership_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], owned: bool
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    memory = CentralMemory.get_memory_instance()
    results = await memory.get_attack_results_async(scenario_result_id=str(stored.id))
    result = next(item for item in results if item.outcome != AttackOutcome.ERROR)
    conversation_id = result.conversation_id
    expected = ConversationMessagesResponse(conversation_id=conversation_id, messages=[], target_response_status=None)
    reader = MagicMock(spec=AttackService)
    reader.get_conversation_messages_async = AsyncMock(return_value=expected)
    with (
        patch.object(memory, "get_attack_results_async", new_callable=AsyncMock, side_effect=[[], [result]]),
        patch("pyrit.backend.services.attack_service.get_attack_service", return_value=reader),
    ):
        response = await service.get_conversation_async(
            scenario_result_id=str(stored.id) if owned else str(uuid.uuid4()),
            conversation_id=conversation_id,
        )
    if owned:
        assert response is expected
        assert reader.get_conversation_messages_async.await_args.kwargs == {
            "attack_result_id": str(result.attack_result_id),
            "conversation_id": conversation_id,
        }
    else:
        assert response is None
        reader.get_conversation_messages_async.assert_not_awaited()


async def test_rerun_rejects_changed_target_instead_of_using_current_defaults_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    replacement = MockPromptTarget(id="replacement")
    with (
        patch.object(service._configuration_resolver, "resolve_target", return_value=replacement),
        patch.object(
            replacement,
            "get_identifier",
            return_value=ComponentIdentifier(class_name="ChangedTarget", class_module="tests"),
        ),
    ):
        with pytest.raises(ScenarioRunConflictError, match="saved target changed"):
            await service.get_launch_configuration_async(str(stored.id))


async def test_a_run_saved_with_a_removed_technique_opens_and_says_what_to_select_instead_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget], monkeypatch: pytest.MonkeyPatch
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    saved = {**stored.metadata[_LAUNCH_REQUEST_METADATA_KEY], "techniques": ["old"]}
    await service._memory.update_scenario_metadata_fields_async(
        scenario_result_id=str(stored.id), fields={_LAUNCH_REQUEST_METADATA_KEY: saved}
    )
    monkeypatch.setattr(_OfflineTechnique, "__removed_techniques__", {"old": "Select the dataset 'new' instead."})

    assert await service.get_run_async(scenario_result_id=str(stored.id)) is not None
    with pytest.raises(ValueError, match="Select the dataset 'new' instead"):
        await service.get_launch_configuration_async(str(stored.id))
    with pytest.raises(ValueError, match="Select the dataset 'new' instead"):
        await service.resume_run_async(scenario_result_id=str(stored.id))


@pytest.fixture
def selected_adversarial_factory(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> Iterator[None]:
    techniques = AttackTechniqueRegistry()
    techniques.register_from_factories([AttackTechniqueFactory(name="direct", attack_class=RedTeamingAttack)])
    with patch.object(AttackTechniqueRegistry, "get_registry_singleton", return_value=techniques):
        yield None


@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize("legacy_references", [False, True])
async def test_rerun_pins_selected_adversarial_identity_and_rejects_replacement_async(
    *,
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    selected_adversarial_factory: None,
    implicit: bool,
    legacy_references: bool,
) -> None:
    service, _ = resume_environment
    registry = TargetRegistry.get_registry_singleton()
    adversarial = MockPromptTarget()
    registry_name = "adversarial_chat" if implicit else "saved-adversarial"
    registry.instances.register(adversarial, name=registry_name)
    response = await service.start_run_async(
        request=RunScenarioRequest(
            scenario_name=_SCENARIO_NAME,
            target_name=_TARGET_NAME,
            adversarial_target_name=None if implicit else registry_name,
            include_baseline=False,
        )
    )
    await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
    stored = await service._memory.get_scenario_result_header_async(scenario_result_id=response.scenario_result_id)
    assert stored is not None
    assert (
        stored.metadata[_LAUNCH_REFERENCES_METADATA_KEY]["adversarial_target_hash"] == adversarial.get_identifier().hash
    )
    restored = await service.get_launch_configuration_async(response.scenario_result_id)
    assert restored is not None and restored.adversarial_target_name == (None if implicit else registry_name)

    class ReplacementAdversarial(MockPromptTarget):
        pass

    registry.instances.unregister(registry_name)
    registry.instances.register(ReplacementAdversarial(), name=registry_name)
    if legacy_references:
        stored.metadata[_LEGACY_LAUNCH_REFERENCES_METADATA_KEY] = stored.metadata.pop(_LAUNCH_REFERENCES_METADATA_KEY)
    expected_error = "saved adversarial target changed" if legacy_references else "saved scan dependencies changed"
    count_before = len(await service._memory.get_scenario_results_async())
    with (
        patch.object(service._memory, "get_scenario_result_header_async", new_callable=AsyncMock, return_value=stored),
        patch("pyrit.scenario.datasets.scenario_datasets.load_datasets_async", new_callable=AsyncMock) as prepare,
    ):
        with pytest.raises(ScenarioRunConflictError, match=expected_error):
            await service.get_launch_configuration_async(response.scenario_result_id)
        prepare.assert_not_awaited()
    assert len(await service._memory.get_scenario_results_async()) == count_before


async def test_rerun_rejects_unverifiable_old_adversarial_selection_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    selected_adversarial_factory: None,
) -> None:
    service, target = resume_environment
    with override_default_adversarial_target(target):
        stored = await _create_failed_run_async(target=target, legacy=False)
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["adversarial_target_name"] = _TARGET_NAME
    with patch.object(service._memory, "get_scenario_result_header_async", new_callable=AsyncMock, return_value=stored):
        with pytest.raises(ScenarioRunConflictError, match="adversarial target identity is unavailable"):
            await service.get_launch_configuration_async(str(stored.id))


@pytest.mark.parametrize("selection", ["unchanged", "registry-drift", "different-valid-reference"])
async def test_rerun_validates_named_scorer_against_source_and_saved_result_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], selection: str
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    scorer = SubStringScorer(substring="default" if selection == "unchanged" else "changed")
    original_hash = stored.objective_scorer_identifier.hash
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["objective_scorer"] = {
        "registry_name": "saved-objective",
        "identifier_hash": scorer.get_identifier().hash if selection == "different-valid-reference" else original_hash,
    }
    with patch.object(ScorerRegistry, "_discover"):
        scorers = ScorerRegistry()
    scorers.instances.register(scorer, name="saved-objective")
    with (
        patch.object(ScorerRegistry, "get_registry_singleton", return_value=scorers),
        patch.object(ScenarioRegistry, "supports_objective_scorer", return_value=True),
        patch.object(service._memory, "get_scenario_result_header_async", new_callable=AsyncMock, return_value=stored),
    ):
        if selection == "unchanged":
            restored = await service.get_launch_configuration_async(str(stored.id))
            assert restored is not None and restored.objective_scorer.identifier_hash == original_hash
        else:
            with pytest.raises(ValueError, match="changed"):
                await service.get_launch_configuration_async(str(stored.id))


async def test_resume_missing_run_async(resume_environment: tuple[ScenarioRunService, MockPromptTarget]) -> None:
    service, _ = resume_environment
    with pytest.raises(ScenarioRunNotFoundError, match="not found"):
        await service.resume_run_async(scenario_result_id="00000000-0000-0000-0000-000000000001")


async def test_resume_rejects_missing_target_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    TargetRegistry.get_registry_singleton().instances.unregister(_TARGET_NAME)
    with pytest.raises(ValueError, match="[Tt]arget"):
        await service.resume_run_async(scenario_result_id=str(stored.id))


async def test_resume_rejects_target_drift_without_changing_saved_results_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    run_id = str(stored.id)
    changed_identifier = target.get_identifier().model_copy(update={"class_name": "ChangedMockTarget"})
    target.prompt_sent.clear()
    with patch.object(target, "get_identifier", return_value=changed_identifier):
        with pytest.raises(ValueError, match="saved scenario dependencies changed: objective_target"):
            await service.resume_run_async(scenario_result_id=run_id)
    after = await CentralMemory.get_memory_instance().get_scenario_results_async(scenario_result_ids=[run_id])
    assert after[0].model_dump() == stored.model_dump()
    assert target.prompt_sent == []


async def test_overlapping_resume_requests_only_initialize_once_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def fail_launch_async(*, request: RunScenarioRequest, initial_metadata: Mapping[str, Any]) -> None:
        assert initial_metadata == {}
        entered.set()
        await release.wait()
        raise ValueError("Synthetic initialization failure")

    with patch.object(service, "_start_run_locked_async", side_effect=fail_launch_async) as start:
        first = asyncio.create_task(service.resume_run_async(scenario_result_id=str(stored.id)))
        await wait_for_event_async(event=entered, tasks=[first])
        with pytest.raises(ScenarioRunConflictError, match="already being resumed"):
            await service.resume_run_async(scenario_result_id=str(stored.id))
        with pytest.raises(ScenarioRunConflictError, match="already being resumed"):
            await service.start_run_async(
                request=RunScenarioRequest(
                    scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, scenario_result_id=str(stored.id)
                )
            )
        release.set()
        with pytest.raises(ValueError, match="Synthetic initialization"):
            await first
        assert start.await_count == 1


async def test_fresh_launch_saves_only_nonsecret_resume_inputs_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, _ = resume_environment
    with patch.object(service, "_run_initializers_async", new_callable=AsyncMock):
        response = await service.start_run_async(
            request=RunScenarioRequest(
                scenario_name=_SCENARIO_NAME,
                target_name=_TARGET_NAME,
                adversarial_target_name=_TARGET_NAME,
                include_baseline=False,
                labels=_LABELS,
                initializers=["test-initializer"],
                initializer_args={"test-initializer": {"api_key": "never-persist-this"}},
                scenario_params={"marker": "saved", "incompatible_technique_policy": "raise"},
                max_concurrency=1,
            )
        )
        await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
    stored = await CentralMemory.get_memory_instance().get_scenario_result_header_async(
        scenario_result_id=response.scenario_result_id
    )
    assert stored is not None
    saved = stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]
    assert saved["target_name"] == _TARGET_NAME
    assert saved["adversarial_target_name"] == _TARGET_NAME
    assert saved["max_concurrency"] == 1
    assert saved["include_baseline"] is False
    assert saved["incompatible_technique_policy"] == "raise"
    assert stored.metadata["incompatible_technique_policy"] == "raise"
    assert not {"initializer_args", "initializers", "scenario_params", "labels"} & saved.keys()
    assert "never-persist-this" not in str(stored.metadata)


async def test_invalid_saved_compatibility_policy_is_rejected_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["incompatible_technique_policy"] = "unknown"

    with pytest.raises(ScenarioRunConflictError, match="saved incompatible-technique policy is invalid"):
        service._restore_launch_request(stored=stored)


async def test_resumed_run_uses_existing_fifo_scheduler_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    run_id = str(stored.id)
    hold_active = asyncio.Event()
    entered = asyncio.Event()

    async def hold_run_async(*, scenario_result_id: str) -> None:
        entered.set()
        await hold_active.wait()

    with patch.object(service, "_execute_run_async", side_effect=hold_run_async):
        active = await service.start_run_async(
            request=RunScenarioRequest(scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, max_concurrency=1)
        )
        await asyncio.wait_for(entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
        resumed = await service.resume_run_async(scenario_result_id=run_id)
        assert resumed.status == ScenarioRunState.QUEUED
        assert resumed.queue_position == 1
        assert resumed.active_scenario_result_id == active.scenario_result_id
        assert resumed.completed_at is None
        assert resumed.started_at is None
        with patch.object(service, "_prepare_run_async") as prepare:
            with pytest.raises(ScenarioRunConflictError, match="already scheduled"):
                await service.resume_run_async(scenario_result_id=run_id)
            prepare.assert_not_called()
        assert [entry.scenario_result_id for entry in service.get_queue_snapshot().queued] == [run_id]
        await service.cancel_run_async(scenario_result_id=run_id)
        hold_active.set()


async def test_resume_missing_scenario_registration_is_explicit_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    registry = ScenarioRegistry.get_registry_singleton()
    with patch.object(registry, "get_class", side_effect=KeyError("Scenario is no longer registered")):
        with pytest.raises(ValueError, match="no longer registered"):
            await service.resume_run_async(scenario_result_id=str(stored.id))


@pytest.mark.parametrize(("technique", "advice"), [("old", " .*Select the dataset 'new' instead"), ("direct", "$")])
async def test_rerun_after_a_version_change_also_names_a_removed_technique_async(
    *,
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    monkeypatch: pytest.MonkeyPatch,
    technique: str,
    advice: str,
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    monkeypatch.setattr(_OfflineResumeScenario, "VERSION", _OfflineResumeScenario.VERSION + 1)
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["techniques"] = [technique]
    monkeypatch.setattr(_OfflineTechnique, "__removed_techniques__", {"old": "Select the dataset 'new' instead."})

    with patch.object(service._memory, "get_scenario_result_header_async", new_callable=AsyncMock, return_value=stored):
        with pytest.raises(
            ScenarioRunConflictError,
            match=f"^The scenario version changed. Start a new configuration explicitly.{advice}",
        ):
            await service.get_launch_configuration_async(str(stored.id))


@pytest.mark.parametrize("missing", [name for name in _LAUNCH_REQUEST_FIELDS if name not in _OPTIONAL_LAUNCH_FIELDS])
async def test_resume_incomplete_saved_configuration_never_uses_defaults_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], missing: str
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    del stored.metadata[_LAUNCH_REQUEST_METADATA_KEY][missing]
    (
        await CentralMemory.get_memory_instance().update_scenario_metadata_async(
            scenario_result_id=str(stored.id), metadata=stored.metadata
        )
    )
    with patch.object(service, "_prepare_run_async") as prepare:
        with pytest.raises(ScenarioRunConflictError, match="incomplete"):
            await service.resume_run_async(scenario_result_id=str(stored.id))
        prepare.assert_not_called()


@pytest.mark.parametrize("path", ["resume", "rerun", "run_api_continuation"])
async def test_exact_list_saved_under_the_earlier_field_name_fails_loudly_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], path: str
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    # The first launches with an exact list kept it under example_selection.
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["example_selection"] = {
        "examples": [
            {
                "selection_key": f"dataset:named:{_DATASET_NAME}",
                "example_id": str(uuid.uuid4()),
                "fingerprint": "ab" * 32,
            }
        ]
    }
    await CentralMemory.get_memory_instance().update_scenario_metadata_async(
        scenario_result_id=str(stored.id), metadata=stored.metadata
    )
    target.prompt_sent.clear()
    count_before = len(await service._memory.get_scenario_results_async())

    with pytest.raises(ScenarioRunConflictError, match="list of seed groups in an earlier format"):
        if path == "resume":
            await service.resume_run_async(scenario_result_id=str(stored.id))
        elif path == "rerun":
            await service.get_launch_configuration_async(str(stored.id))
        else:
            await service.start_run_async(
                request=RunScenarioRequest(
                    scenario_result_id=str(stored.id),
                    scenario_name=_SCENARIO_NAME,
                    target_name=_TARGET_NAME,
                    max_concurrency=1,
                    max_retries=0,
                    include_baseline=False,
                    labels=_LABELS,
                )
            )

    # Nothing ran, so the scenario's default datasets never stood in for the saved list.
    assert target.prompt_sent == []
    assert len(await service._memory.get_scenario_results_async()) == count_before
    after = await service._memory.get_scenario_result_header_async(scenario_result_id=str(stored.id))
    assert after is not None and after.scenario_run_state == ScenarioRunState.FAILED


async def test_run_saved_without_an_exact_list_under_the_earlier_field_name_still_resumes_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["example_selection"] = None
    await CentralMemory.get_memory_instance().update_scenario_metadata_async(
        scenario_result_id=str(stored.id), metadata=stored.metadata
    )
    target.prompt_sent.clear()

    response = await service.resume_run_async(scenario_result_id=str(stored.id))
    await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)

    assert target.prompt_sent == [_SECOND_OBJECTIVE]
    detail = await service.get_run_async(scenario_result_id=str(stored.id))
    assert detail is not None and detail.status == ScenarioRunState.COMPLETED


@pytest.mark.parametrize(
    "seed_groups",
    [
        None,
        SeedGroupQuery(),
        SeedGroupQuery(max_seed_groups="all"),
        SeedGroupQuery(dataset_names=[_DATASET_NAME], max_seed_groups=1, data_types=["text"]),
        [SeedGroupInput(objective="typed goal")],
    ],
    ids=["omitted", "empty", "all", "query", "list"],
)
async def test_saved_seed_groups_round_trip_async(
    *,
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    seed_groups: SeedGroupQuery | list[SeedGroupInput] | None,
) -> None:
    service, _ = resume_environment
    request = RunScenarioRequest(scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, seed_groups=seed_groups)
    prepared = await service._prepare_run_async(request=request)
    run_id = prepared.runner.scenario_result_id
    assert run_id is not None

    configuration = await service.get_launch_configuration_async(run_id)

    assert configuration is not None and configuration.seed_groups == seed_groups
    validated = RunScenarioRequest.model_validate(configuration.model_dump(exclude_unset=True))
    assert validated.seed_groups == seed_groups


@pytest.mark.parametrize("stop_on_success", [False, True])
async def test_the_launch_configuration_returns_the_parameters_that_the_run_started_with_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget], stop_on_success: bool
) -> None:
    service, _ = resume_environment
    launched = {
        "marker": "launched",
        "incompatible_technique_policy": "skip",
        "stop_on_success": stop_on_success,
        "trials_per_objective": 1,
    }
    run = await service.start_run_async(
        request=RunScenarioRequest(scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, scenario_params=launched)
    )
    await _wait_for_run_completion_async(service=service, scenario_result_id=run.scenario_result_id)
    finished = await service.get_run_async(scenario_result_id=run.scenario_result_id)
    configuration = await service.get_launch_configuration_async(run.scenario_result_id)

    assert finished is not None and finished.status is ScenarioRunState.COMPLETED, finished
    assert configuration is not None and configuration.scenario_params == launched


class _UnsortedTechnique(ScenarioTechnique):
    ALL = ("all", {"all"})
    SECOND_BY_NAME = ("second", set[str]())
    FIRST_BY_NAME = ("first", set[str]())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _TwoTechniqueScenario(_OfflineResumeScenario):
    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _UnsortedTechnique

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name=technique.value,
                attack_technique=AttackTechnique(
                    attack=PromptSendingAttack(
                        objective_target=context.objective_target,
                        attack_scoring_config=AttackScoringConfig(objective_scorer=self._objective_scorer),
                        # Tells the techniques apart.
                        max_attempts_on_failure=len(technique.value),
                    )
                ),
                seed_groups=_first_objective_first(context.seed_groups),
            )
            for technique in context.scenario_techniques
        ]


@pytest.mark.parametrize("stop_on_success", [False, True])
async def test_a_run_of_the_default_techniques_resumes_in_the_order_it_started_with_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget], stop_on_success: bool
) -> None:
    service, target = resume_environment
    ScenarioRegistry.get_registry_singleton().register_class(_TwoTechniqueScenario, name="offline.two_techniques")
    original_send = target._send_prompt_to_target_async

    async def fail_second_async(*, normalized_conversation: list[Message]) -> list[Message]:
        if normalized_conversation[-1].get_value() == _SECOND_OBJECTIVE:
            raise RuntimeError("Synthetic target failure")
        return await original_send(normalized_conversation=normalized_conversation)

    with patch.object(target, "_send_prompt_to_target_async", side_effect=fail_second_async):
        run = await service.start_run_async(
            request=RunScenarioRequest(
                scenario_name="offline.two_techniques",
                target_name=_TARGET_NAME,
                scenario_params={"stop_on_success": stop_on_success},
            )
        )
        await _wait_for_run_completion_async(service=service, scenario_result_id=run.scenario_result_id)
    failed = await service.get_run_async(scenario_result_id=run.scenario_result_id)
    assert failed is not None and failed.status is ScenarioRunState.FAILED, failed

    await service.resume_run_async(scenario_result_id=run.scenario_result_id)
    await _wait_for_run_completion_async(service=service, scenario_result_id=run.scenario_result_id)

    resumed = await service.get_run_async(scenario_result_id=run.scenario_result_id)
    assert resumed is not None and resumed.status is ScenarioRunState.COMPLETED, resumed


# The launch record v1.2.1 stored for a run with dataset settings, with this fixture's names. Main added one key.
_SAVED_REQUEST_V1_2_1: dict[str, Any] = {
    "adversarial_target_name": None,
    "max_concurrency": 4,
    "max_retries": 0,
    "datasets": {
        "sources": [{"name": _DATASET_NAME, "max_size": 3, "fetch": None}],
        "max_per_dataset": "default",
        "max_total": 2,
        "fetch": None,
        "filters": None,
    },
    "dataset_names": None,
    "max_dataset_size": "default",
    "dataset_filters": None,
    "technique_override": None,
    "objective_scorer": None,
    "scenario_name": _SCENARIO_NAME,
    "target_name": _TARGET_NAME,
    "techniques": None,
    "include_baseline": False,
    "incompatible_technique_policy": "skip",
}
_SAVED_REQUEST_MAIN: dict[str, Any] = {"scoring_target_name": None, **_SAVED_REQUEST_V1_2_1}


_SAVED_DATASETS: dict[str, Any] = _SAVED_REQUEST_V1_2_1["datasets"]
_FETCH_DATASETS = {**_SAVED_DATASETS, "fetch": "always", "sources": [{"name": _DATASET_NAME, "fetch": "never"}]}
_QUERY = SeedGroupQuery(dataset_names=[_DATASET_NAME], max_seed_groups=2)


@pytest.mark.parametrize("saved", [_SAVED_REQUEST_V1_2_1, _SAVED_REQUEST_MAIN], ids=["v1.2.1", "main"])
@pytest.mark.parametrize(
    ("fields", "seed_groups"),
    [
        ({}, _QUERY),
        ({"datasets": _FETCH_DATASETS}, _QUERY),
        ({"datasets": None}, None),
        ({"datasets": {"max_per_dataset": 2, "fetch": None}}, SeedGroupQuery(max_seed_groups=2)),
        ({"datasets": None, "dataset_names": [_DATASET_NAME], "max_dataset_size": 2}, _QUERY),
        (
            {"datasets": None, "max_dataset_size": "all", "dataset_filters": {"data_types": ["text"]}},
            SeedGroupQuery(max_seed_groups="all", data_types=["text"]),
        ),
    ],
    ids=["datasets", "fetch", "defaults", "per_dataset", "separate_fields", "filters"],
)
@pytest.mark.parametrize("launch", ["resume", "rerun"])
async def test_a_run_saved_before_seed_groups_resumes_and_reruns_async(
    *,
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
    saved: dict[str, Any],
    fields: dict[str, Any],
    seed_groups: SeedGroupQuery | None,
    launch: str,
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    document = {**saved, **fields}
    await service._memory.update_scenario_metadata_fields_async(
        scenario_result_id=str(stored.id), fields={_LAUNCH_REQUEST_METADATA_KEY: document}
    )
    target.prompt_sent.clear()

    configuration = await service.get_launch_configuration_async(str(stored.id))
    assert configuration is not None and configuration.seed_groups == seed_groups
    if launch == "resume":
        run = await service.resume_run_async(scenario_result_id=str(stored.id))
    else:
        run = await service.start_run_async(
            request=RunScenarioRequest.model_validate(configuration.model_dump(exclude_unset=True))
        )
    await _wait_for_run_completion_async(service=service, scenario_result_id=run.scenario_result_id)

    finished = await service.get_run_async(scenario_result_id=run.scenario_result_id)
    assert finished is not None and finished.status is ScenarioRunState.COMPLETED, finished
    expected = [_SECOND_OBJECTIVE] if launch == "resume" else [_FIRST_OBJECTIVE, _SECOND_OBJECTIVE]
    assert sorted(target.prompt_sent) == sorted(expected)
    # The stored document is converted when it's read, and never rewritten.
    after = await service._memory.get_scenario_result_header_async(scenario_result_id=str(stored.id))
    assert after is not None and after.metadata[_LAUNCH_REQUEST_METADATA_KEY] == document


async def test_a_run_saved_without_a_limit_reruns_with_its_scenarios_old_one_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], monkeypatch: pytest.MonkeyPatch
) -> None:
    service, target = resume_environment
    monkeypatch.setitem(saved_dataset_settings._OLD_LIMIT_PER_DATASET_BY_SCENARIO, _SCENARIO_NAME, 1)
    stored = await _create_failed_run_async(target=target, legacy=False)
    document = {**_SAVED_REQUEST_V1_2_1, "datasets": {"sources": [{"name": _DATASET_NAME}]}}
    await service._memory.update_scenario_metadata_fields_async(
        scenario_result_id=str(stored.id), fields={_LAUNCH_REQUEST_METADATA_KEY: document}
    )
    target.prompt_sent.clear()

    configuration = await service.get_launch_configuration_async(str(stored.id))
    assert configuration is not None
    assert configuration.seed_groups == SeedGroupQuery(dataset_names=[_DATASET_NAME], max_seed_groups=1)
    run = await service.start_run_async(
        request=RunScenarioRequest.model_validate(configuration.model_dump(exclude_unset=True))
    )
    await _wait_for_run_completion_async(service=service, scenario_result_id=run.scenario_result_id)

    assert len(target.prompt_sent) == 1


@pytest.mark.parametrize("launch", ["resume", "rerun"])
async def test_a_run_saved_with_a_selection_resumes_and_reruns_its_list_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], launch: str
) -> None:
    service, target = resume_environment
    original_send = target._send_prompt_to_target_async
    seed_groups = [{"objective": _FIRST_OBJECTIVE}, {"objective": _SECOND_OBJECTIVE}]

    async def fail_second_async(*, normalized_conversation: list[Message]) -> list[Message]:
        if normalized_conversation[-1].get_value() == _SECOND_OBJECTIVE:
            raise RuntimeError("Synthetic target failure")
        return await original_send(normalized_conversation=normalized_conversation)

    request = RunScenarioRequest.model_validate(
        {
            "scenario_name": _SCENARIO_NAME,
            "target_name": _TARGET_NAME,
            "include_baseline": False,
            "max_concurrency": 1,
            "seed_groups": seed_groups,
        }
    )
    with patch.object(target, "_send_prompt_to_target_async", side_effect=fail_second_async):
        first = await service.start_run_async(request=request)
        await _wait_for_run_completion_async(service=service, scenario_result_id=first.scenario_result_id)
    stored = await service._memory.get_scenario_result_header_async(scenario_result_id=first.scenario_result_id)
    assert stored is not None and stored.scenario_run_state is ScenarioRunState.FAILED
    # Main's shape, which v1.2.1 didn't have.
    document = {
        name: value for name, value in stored.metadata[_LAUNCH_REQUEST_METADATA_KEY].items() if name != "seed_groups"
    }
    document.update(
        datasets=None,
        dataset_names=None,
        max_dataset_size="default",
        dataset_filters=None,
        seed_group_selection={"seed_groups": seed_groups},
    )
    await service._memory.update_scenario_metadata_fields_async(
        scenario_result_id=first.scenario_result_id, fields={_LAUNCH_REQUEST_METADATA_KEY: document}
    )
    target.prompt_sent.clear()

    if launch == "resume":
        run = await service.resume_run_async(scenario_result_id=first.scenario_result_id)
    else:
        configuration = await service.get_launch_configuration_async(first.scenario_result_id)
        assert configuration is not None and isinstance(configuration.seed_groups, list)
        run = await service.start_run_async(
            request=RunScenarioRequest.model_validate(configuration.model_dump(exclude_unset=True))
        )
    await _wait_for_run_completion_async(service=service, scenario_result_id=run.scenario_result_id)

    finished = await service.get_run_async(scenario_result_id=run.scenario_result_id)
    assert finished is not None and finished.status is ScenarioRunState.COMPLETED, finished
    expected = [_SECOND_OBJECTIVE] if launch == "resume" else [_FIRST_OBJECTIVE, _SECOND_OBJECTIVE]
    assert sorted(target.prompt_sent) == sorted(expected)


@pytest.mark.parametrize("launch", ["resume", "rerun"])
async def test_a_run_without_dataset_names_resumes_its_datasets_and_reruns_today_s_default_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], launch: str
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    await service._memory.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="new default objective", dataset_name="new-default")], added_by="offline-test"
    )
    await service._memory.update_scenario_metadata_fields_async(
        scenario_result_id=str(stored.id),
        fields={_LAUNCH_REQUEST_METADATA_KEY: {**_SAVED_REQUEST_V1_2_1, "datasets": {"max_total": 2}}},
    )
    target.prompt_sent.clear()

    with patch.object(_OfflineResumeScenario, "DEFAULT_DATASET", "new-default"):
        if launch == "resume":
            run = await service.resume_run_async(scenario_result_id=str(stored.id))
        else:
            configuration = await service.get_launch_configuration_async(str(stored.id))
            assert configuration is not None and configuration.seed_groups == SeedGroupQuery(max_seed_groups=2)
            run = await service.start_run_async(request=configuration)
        await _wait_for_run_completion_async(service=service, scenario_result_id=run.scenario_result_id)

    finished = await service.get_run_async(scenario_result_id=run.scenario_result_id)
    assert finished is not None and finished.status is ScenarioRunState.COMPLETED, finished
    assert target.prompt_sent == [_SECOND_OBJECTIVE if launch == "resume" else "new default objective"]


async def test_resume_older_launch_record_without_adversarial_selection_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    del stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["adversarial_target_name"]
    request = service._restore_launch_request(stored=stored)
    assert request.adversarial_target_name is None


async def test_resume_takes_operation_id_from_the_run_header_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    request = service._restore_launch_request(stored=stored)
    assert request.operation_id == _OPERATION_ID
    stored.operation_id = None
    assert service._restore_launch_request(stored=stored).operation_id is None


async def test_resume_restores_selected_adversarial_target_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    adversarial = MockPromptTarget()
    TargetRegistry.get_registry_singleton().instances.register(adversarial, name="saved-adversarial")
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["adversarial_target_name"] = "saved-adversarial"
    (
        await CentralMemory.get_memory_instance().update_scenario_metadata_async(
            scenario_result_id=str(stored.id), metadata=stored.metadata
        )
    )
    with patch.object(service, "_enqueue_run_async", wraps=service._enqueue_run_async) as enqueue:
        response = await service.resume_run_async(scenario_result_id=str(stored.id))
        await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
    assert enqueue.await_args.kwargs["scheduled"].adversarial_target is adversarial


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_concurrency", None),
        ("max_concurrency", 0),
        ("max_concurrency", "1"),
        ("max_retries", -1),
        ("include_baseline", None),
        ("include_baseline", "false"),
        ("scenario_name", ""),
        ("target_name", " "),
        ("adversarial_target_name", 42),
        ("techniques", "direct"),
        ("dataset_names", "dataset"),
        ("max_dataset_size", 0),
        ("dataset_filters", {"unsupported": ["value"]}),
        ("seed_group_selection", {"seed_groups": [{"unsupported": "value"}]}),
        ("seed_groups", {"max_seed_groups": 0}),
        ("seed_groups", [{"unsupported": "value"}]),
    ],
)
async def test_resume_invalid_saved_configuration_is_rejected_before_initialization_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], field: str, value: object
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY][field] = value
    with (
        patch.object(service._memory, "get_scenario_result_header_async", return_value=stored),
        patch.object(service, "_prepare_run_async") as prepare,
    ):
        with pytest.raises(ScenarioRunConflictError, match="incomplete|invalid|empty"):
            await service.resume_run_async(scenario_result_id=str(stored.id))
        prepare.assert_not_called()


@pytest.mark.parametrize("launch", ["resume", "rerun"])
async def test_a_saved_parameter_that_the_scenario_dropped_is_named_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], launch: str
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY] = {**_SAVED_REQUEST_V1_2_1, "datasets": None}
    identifier = stored.scenario_identifier
    stored.scenario_identifier = identifier.model_copy(update={"params": {**identifier.params, "goal_texts": ["Hi"]}})
    start = service.resume_run_async if launch == "resume" else service.get_launch_configuration_async
    with (
        patch.object(service._memory, "get_scenario_result_header_async", return_value=stored),
        pytest.raises(ValueError, match="goal_texts"),
    ):
        await start(scenario_result_id=str(stored.id))


@pytest.mark.parametrize("missing", ["techniques", "datasets"])
async def test_resume_missing_canonical_selection_never_uses_current_defaults_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], missing: str
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    stored.scenario_identifier = stored.scenario_identifier.model_copy(update={missing: None})
    with (
        patch.object(service._memory, "get_scenario_result_header_async", return_value=stored),
        patch.object(service, "_prepare_run_async") as prepare,
    ):
        with pytest.raises(ScenarioRunConflictError, match="missing techniques or datasets"):
            await service.resume_run_async(scenario_result_id=str(stored.id))
        prepare.assert_not_called()


async def test_restore_launch_request_keeps_saved_settings_and_canonical_params_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    saved = stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]
    saved.update(
        adversarial_target_name="saved-adversarial",
        techniques=["direct:converter.saved"],
        dataset_names=["saved-dataset"],
        max_dataset_size=7,
        dataset_filters={"harm_categories": ["test"]},
        max_concurrency=3,
        max_retries=2,
        include_baseline=False,
        scenario_result_id="different-result-id",
        initializers=["do-not-rerun"],
        initializer_args={"do-not-rerun": {"value": "do-not-use"}},
        scenario_params={"marker": "do-not-use"},
        labels={"operation": "do-not-use"},
    )

    request = service._restore_launch_request(stored=stored)

    assert request.seed_groups == SeedGroupQuery(
        dataset_names=["saved-dataset"], max_seed_groups=7, harm_categories=["test"]
    )
    # The run saved its policy, so the deprecated request field no longer matters.
    assert (request.scenario_error_policy, request.max_retries) == (ScenarioErrorPolicy(max_error_percent=0), None)
    fields = [
        name for name in _LAUNCH_REQUEST_FIELDS if name not in ("seed_groups", "scenario_error_policy", "max_retries")
    ]
    assert {name: getattr(request, name) for name in fields} == {name: saved[name] for name in fields}
    assert request.operation_id == _OPERATION_ID
    assert request.scenario_result_id == str(stored.id)
    assert request.scenario_params == {
        "marker": "original",
        "incompatible_technique_policy": "skip",
        # The identity leaves out a single trial and an unset stop_on_success, which the restore fills in.
        "trials_per_objective": 1,
        "stop_on_success": False,
    }
    assert request.labels == _LABELS
    assert request.initializers is None
    assert request.initializer_args is None


@pytest.mark.parametrize(
    ("max_retries", "expected"),
    [
        (0, ScenarioErrorPolicy(max_error_percent=0)),
        (
            1,
            ScenarioErrorPolicy(
                max_error_percent=1, skip_technique_if_errors_over_percent=None, max_starting_errors=None
            ),
        ),
    ],
)
async def test_restore_reads_a_run_saved_before_error_policies_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget], max_retries: int, expected: ScenarioErrorPolicy
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    del stored.metadata[ScenarioErrorPolicy.METADATA_KEY]
    saved = stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]
    del saved["scenario_error_policy"]
    saved["max_retries"] = max_retries

    request = service._restore_launch_request(stored=stored)

    assert (request.scenario_error_policy, request.max_retries) == (expected, None)


async def test_copying_a_run_that_was_never_planned_keeps_its_max_retries_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    # It failed while its datasets were loading, so nobody knows how many attacks it has.
    del stored.metadata[ScenarioErrorPolicy.METADATA_KEY]
    del stored.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]
    stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["max_retries"] = 1

    request = service._restore_launch_request(stored=stored)

    assert (request.scenario_error_policy, request.max_retries) == (None, 1)


@pytest.mark.parametrize("requested", [None, ScenarioErrorPolicy(max_error_percent=0, max_starting_errors=2)])
async def test_a_run_resumes_with_its_own_scenario_error_policy_async(
    *, resume_environment: tuple[ScenarioRunService, MockPromptTarget], requested: ScenarioErrorPolicy | None
) -> None:
    service, _ = resume_environment
    prepared = await service._prepare_run_async(
        request=RunScenarioRequest(
            scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, scenario_error_policy=requested
        )
    )
    expected = requested or ScenarioErrorPolicy()
    assert prepared.runner.scenario.settings.scenario_error_policy == expected
    run_id = str(prepared.runner.scenario_result_id)
    stored = await service._memory.get_scenario_result_header_async(scenario_result_id=run_id)
    assert stored is not None

    # A default set later doesn't change the run, or a new run that copies it.
    set_default_value(
        class_type=Scenario, parameter_name="scenario_error_policy", value=ScenarioErrorPolicy(max_error_percent=50)
    )
    try:
        assert service._restore_launch_request(stored=stored).scenario_error_policy == expected
    finally:
        reset_default_values()


async def test_explicit_start_still_resumes_older_runs_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=True)
    target.prompt_sent.clear()
    response = await service.start_run_async(
        request=RunScenarioRequest(
            scenario_result_id=str(stored.id),
            scenario_name=_SCENARIO_NAME,
            target_name=_TARGET_NAME,
            max_concurrency=1,
            max_retries=0,
            include_baseline=False,
            labels=_LABELS,
        )
    )
    await _wait_for_run_completion_async(service=service, scenario_result_id=response.scenario_result_id)
    assert response.scenario_result_id == str(stored.id)
    assert target.prompt_sent == [_SECOND_OBJECTIVE]
    detail = await service.get_run_async(scenario_result_id=str(stored.id))
    assert detail is not None
    assert detail.status == ScenarioRunState.COMPLETED
    assert detail.error is None
    assert len(detail.failed_attacks) == 1


@pytest.mark.parametrize("state", [ScenarioRunState.IN_PROGRESS, ScenarioRunState.QUEUED, ScenarioRunState.COMPLETED])
async def test_original_start_route_also_guards_resume_admission_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget], state: ScenarioRunState
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    (
        await CentralMemory.get_memory_instance().update_scenario_run_state_async(
            scenario_result_id=str(stored.id), scenario_run_state=state
        )
    )
    with patch.object(service, "_prepare_run_async") as prepare:
        with pytest.raises(ScenarioRunConflictError):
            await service.start_run_async(
                request=RunScenarioRequest(
                    scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, scenario_result_id=str(stored.id)
                )
            )
        prepare.assert_not_called()


async def test_launch_saves_declared_baseline_default_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, _ = resume_environment
    execution_started = asyncio.Event()

    async def hold_execution_async() -> None:
        execution_started.set()
        # The fixture cancels and drains this task during teardown.
        await asyncio.Event().wait()

    parameters = [
        parameter
        if parameter.name != "include_baseline"
        else Parameter(name="include_baseline", description="Custom baseline default", param_type=bool, default=True)
        for parameter in _OfflineResumeScenario.supported_parameters()
    ]
    with (
        patch.object(_OfflineResumeScenario, "BASELINE_ATTACK_POLICY", BaselineAttackPolicy.Disabled),
        patch.object(_OfflineResumeScenario, "supported_parameters", return_value=parameters),
        patch.object(ScenarioRunner, "run_async", side_effect=hold_execution_async),
    ):
        response = await service.start_run_async(
            request=RunScenarioRequest(scenario_name=_SCENARIO_NAME, target_name=_TARGET_NAME, max_concurrency=1)
        )
        await execution_started.wait()
        stored = await CentralMemory.get_memory_instance().get_scenario_result_header_async(
            scenario_result_id=response.scenario_result_id
        )
        assert stored is not None
        assert stored.scenario_run_state == ScenarioRunState.IN_PROGRESS
        assert stored.metadata[_LAUNCH_REQUEST_METADATA_KEY]["include_baseline"] is True


async def test_resume_never_schedules_replacement_result_id_async(
    resume_environment: tuple[ScenarioRunService, MockPromptTarget],
) -> None:
    service, target = resume_environment
    stored = await _create_failed_run_async(target=target, legacy=False)
    replacement = ScenarioRunner(_OfflineResumeScenario(), scenario_result_id="different-result-id")
    with (
        patch.object(service, "_prepare_run_async", return_value=_PreparedRun(runner=replacement)),
        patch.object(service, "_enqueue_run_async") as enqueue,
    ):
        with pytest.raises(ValueError, match="changed the saved result ID"):
            await service.resume_run_async(scenario_result_id=str(stored.id))
        enqueue.assert_not_called()
