# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import os
import tempfile
import uuid
from collections.abc import AsyncGenerator, Callable, Collection, MutableSequence, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
from unittest.mock import AsyncMock, MagicMock, patch

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import Session

from pyrit.common.utils import to_sha256
from pyrit.memory import AzureSQLMemory, CentralMemory, MemoryInterface, PromptMemoryEntry
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AttackOutcome,
    AttackResult,
    AttackResultRole,
    AttackSeedGroup,
    ComponentIdentifier,
    CoPyRITAgentConversation,
    Message,
    MessagePiece,
    ScenarioIdentifier,
    ScenarioResult,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanScorerBinding,
    ScenarioRunPlanSeedGroup,
    ScenarioRunState,
    ScenarioSuiteExecutionEntrySummary,
    ScenarioSuiteExecutionMetadata,
    ScenarioSuiteExecutionStatus,
    ScenarioSuiteExecutionSummary,
    ScenarioSuiteSubmissionState,
    flatten_to_message_pieces,
)
from pyrit.models.catalog import ScenarioRunSummary
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import (
    PromptTarget,
    TargetCapabilities,
    TargetConfiguration,
    Tool,
    ToolProvider,
    collect_tools_async,
    limit_requests_per_minute,
)
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.prompt_target.common.tool_loop import (
    PendingToolCall,
    ToolDispatchResult,
    dispatch_tool_call_async,
    run_tool_loop_async,
)
from pyrit.scenario import (
    AtomicAttack,
    DatasetAttackConfiguration,
    DatasetSource,
    DatasetSourceKind,
    ObjectiveScorerSelector,
    ScenarioContext,
    ScenarioRequirements,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.datasets.dataset_configuration import _ResolvedAttackGroups
from pyrit.score import CompatibleScorers, SubStringScorer, TrueFalseScorer

if TYPE_CHECKING:
    from unittest.mock import _patch

T = TypeVar("T")


def _resolve_attack_groups(
    *, configuration: DatasetAttackConfiguration, groups_by_dataset: dict[str, list[AttackSeedGroup]]
) -> _ResolvedAttackGroups:
    if configuration.source_kind is not DatasetSourceKind.INLINE:
        sources = {source.name: source for source in configuration.sources}
        configuration = configuration.with_overrides(
            sources=[sources.get(name, DatasetSource(name=name)) for name in groups_by_dataset]
        )
    # Each read builds new lists, as a stored read does.
    groups = {name: list(values) for name, values in groups_by_dataset.items()}
    return _ResolvedAttackGroups(configuration=configuration, groups=groups)


def patch_resolved_attack_groups(
    groups_by_dataset: dict[str, list[AttackSeedGroup]],
) -> "_patch[MagicMock | AsyncMock]":
    """
    Resolve every ``DatasetAttackConfiguration`` to these groups, as if they were its stored datasets.

    Launch checks and samples what the configuration resolves, so its limits still apply. A named
    configuration samples these datasets as its sources, keeping a configured source's own limit.
    """

    async def resolve_async(configuration: DatasetAttackConfiguration) -> _ResolvedAttackGroups:
        return _resolve_attack_groups(configuration=configuration, groups_by_dataset=groups_by_dataset)

    return patch.object(
        DatasetAttackConfiguration, "_resolve_attack_groups_async", autospec=True, side_effect=resolve_async
    )


def mock_resolved_attack_groups(groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> AsyncMock:
    """Stand in for a mock configuration's dataset read: these groups, as named datasets with no limits."""
    configuration = DatasetAttackConfiguration(sources=[DatasetSource(name=name) for name in groups_by_dataset])
    return AsyncMock(
        side_effect=lambda: _resolve_attack_groups(configuration=configuration, groups_by_dataset=groups_by_dataset)
    )


async def add_legacy_attack_results_async(memory: MemoryInterface, *, attack_results: Sequence[AttackResult]) -> None:
    """Store attacks attributed only by Operation name, like rows written before Operation IDs existed."""
    with patch.object(MemoryInterface, "_validate_activity_operation"):
        await memory.add_attack_results_to_memory_async(attack_results=attack_results)


async def run_memory_session_async(*, memory: MemoryInterface, operation: Callable[[Session], T]) -> T:
    """Run a test's direct ORM operation on the async memory connection."""
    async with await memory.get_session_async() as session:
        return await session.run_sync(operation)


def make_technique_class(*, techniques: Sequence[str], aggregates: Sequence[str] = ()) -> type[ScenarioTechnique]:
    """
    Build the technique catalog a scenario declaring these names would have.

    ``ScenarioMetadata`` carries the catalog itself so that preset validation and the
    launch path resolve technique tokens through one implementation, so a test building
    metadata by hand needs a catalog that agrees with the names it passes.
    """
    members = [(name.upper(), (name, {"all"})) for name in aggregates]
    members += [(name.upper(), (name, set())) for name in techniques]
    # The functional Enum API builds a new enum class, but the overload ty selects is the
    # member-lookup form, so it infers an instance rather than the class this returns.
    return ScenarioTechnique("MockTechnique", members)  # ty: ignore[invalid-explicit-return]


def make_scenario_identifier(
    *,
    scenario_name: str = "TestScenario",
    scenario_module: str = "tests.unit.mocks",
    version: int = 1,
    objective_target: ComponentIdentifier | None = None,
    objective_scorer: ComponentIdentifier | None = None,
    techniques: list[str] | None = None,
    datasets: list[str] | None = None,
    params: dict[str, Any] | None = None,
    pyrit_version: str | None = None,
) -> ScenarioIdentifier:
    """
    Build a ``ScenarioIdentifier`` for tests.

    Mirrors what ``_build_scenario_identifier`` produces so tests can
    construct a ``ScenarioResult`` without a live scenario.
    """
    extra: dict[str, Any] = {}
    if pyrit_version is not None:
        extra["pyrit_version"] = pyrit_version
    return ScenarioIdentifier(
        class_name=scenario_name,
        class_module=scenario_module,
        version=version,
        techniques=techniques,
        datasets=datasets,
        params=dict(params) if params else {},
        objective_target=objective_target,
        objective_scorer=objective_scorer,
        **extra,
    )


def make_scenario_result(
    *,
    scenario_name: str = "TestScenario",
    scenario_version: int = 1,
    objective_target_identifier: ComponentIdentifier | None = None,
    objective_scorer_identifier: ComponentIdentifier | None = None,
    techniques: list[str] | None = None,
    datasets: list[str] | None = None,
    params: dict[str, Any] | None = None,
    pyrit_version: str | None = None,
    **kwargs: Any,
) -> ScenarioResult:
    """
    Build a ``ScenarioResult`` for tests from flat identity kwargs.

    The identity kwargs (``scenario_name`` / ``scenario_version`` /
    ``objective_target_identifier`` / ``objective_scorer_identifier`` /
    ``techniques`` / ``datasets`` / ``params`` / ``pyrit_version``) are folded
    into a ``ScenarioIdentifier``; all other kwargs pass through to
    ``ScenarioResult``.
    """
    identifier = make_scenario_identifier(
        scenario_name=scenario_name,
        version=scenario_version,
        objective_target=objective_target_identifier,
        objective_scorer=objective_scorer_identifier,
        techniques=techniques,
        datasets=datasets,
        params=params,
        pyrit_version=pyrit_version,
    )
    return ScenarioResult(scenario_identifier=identifier, **kwargs)


SUITE_TIMESTAMP = datetime(2026, 11, 13, tzinfo=UTC)


def make_suite_execution_entry(
    *,
    position: int = 1,
    state: ScenarioRunState | ScenarioSuiteSubmissionState = ScenarioRunState.COMPLETED,
    preset_name: str = "test_preset",
    with_run: bool = True,
) -> ScenarioSuiteExecutionEntrySummary:
    """Build a suite entry snapshot with a child run summary unless ``with_run`` is False."""
    return ScenarioSuiteExecutionEntrySummary(
        entry_id=uuid.uuid4(),
        entry_position=position,
        preset_name=preset_name,
        preset_origin="registered",
        state=state,
        run=(
            ScenarioRunSummary(
                scenario_result_id=str(uuid.uuid4()),
                scenario_name="test_scenario",
                status=state if isinstance(state, ScenarioRunState) else ScenarioRunState.CREATED,
                created_at=SUITE_TIMESTAMP,
                updated_at=SUITE_TIMESTAMP,
            )
            if with_run
            else None
        ),
    )


def make_suite_execution(
    *,
    entries: Sequence[ScenarioSuiteExecutionEntrySummary],
    status: ScenarioSuiteExecutionStatus = ScenarioSuiteExecutionStatus.IN_PROGRESS,
) -> ScenarioSuiteExecutionSummary:
    """Build a suite execution snapshot for ``entries``."""
    return ScenarioSuiteExecutionSummary(
        suite_execution_id=uuid.uuid4(),
        suite_name="test_suite",
        suite_origin="registered",
        status=status,
        created_at=SUITE_TIMESTAMP,
        updated_at=SUITE_TIMESTAMP,
        entries=list(entries),
    )


def make_repeated_trial_scenario_result(
    *,
    objectives: int = 4,
    trials: int = 3,
    successful_trials: dict[int, set[int]] | None = None,
    unsuccessful_outcomes: dict[int, AttackOutcome] | None = None,
    finished_objectives: int | None = None,
    techniques: Sequence[str] = ("base64",),
    baseline: bool = False,
    scorer_per_technique: bool = False,
) -> ScenarioResult:
    """
    Build a ``ScenarioResult`` whose saved plan sends each objective ``trials`` times with each technique.

    ``successful_trials`` maps an objective's index to the trial numbers that succeeded with the
    first technique; the default gives every objective exactly one successful trial. All other
    trials fail, including those of the other techniques and of the optional ``baseline``, unless
    ``unsuccessful_outcomes`` maps the objective's index to another outcome.
    Only the first ``finished_objectives`` objectives have results; the default finishes all.
    """
    if successful_trials is None:
        successful_trials = {index: {index % trials + 1} for index in range(objectives)}
    if finished_objectives is None:
        finished_objectives = objectives
    seeds = [
        ScenarioRunPlanSeedGroup(
            id=f"s{index}", objective_sha256=to_sha256(f"objective {index}"), objective=f"objective {index}"
        )
        for index in range(objectives)
    ]
    groups = [
        ScenarioRunPlanAtomicGroup(
            id=f"{technique}-{trial}",
            atomic_attack_name=f"{technique}_trial_{trial}",
            display_group=technique,
            technique_name=technique,
            technique_eval_hash=f"e-{technique}",
            seed_group_ids=[seed.id for seed in seeds],
            trial_index=trial,
            kind=ScenarioRunPlanGroupKind.BASELINE if technique == "baseline" else ScenarioRunPlanGroupKind.ATTACK,
            objective_scorer_binding=(
                ScenarioRunPlanScorerBinding(candidate_index=candidate, scorer_hash=f"{candidate}" * 64)
                if scorer_per_technique
                else None
            ),
        )
        for candidate, technique in enumerate([*techniques, "baseline"] if baseline else techniques)
        for trial in range(1, trials + 1)
    ]
    plan = ScenarioRunPlan(atomic_groups=groups, seed_groups=seeds)
    attack_results = {
        group.atomic_attack_name: [
            AttackResult(
                conversation_id=f"c-{group.id}-{index}",
                objective=f"objective {index}",
                outcome=(
                    AttackOutcome.SUCCESS
                    if group.display_group in techniques[:1]
                    and group.trial_index in successful_trials.get(index, set())
                    else (unsuccessful_outcomes or {}).get(index, AttackOutcome.FAILURE)
                ),
                attribution_data={
                    "parent_collection": group.atomic_attack_name,
                    "parent_eval_hash": group.technique_eval_hash,
                    "seed_group_id": f"s{index}",
                },
            )
            for index in range(finished_objectives)
        ]
        for group in groups
    }
    return make_scenario_result(
        scenario_name="TrialScenario",
        attack_results=attack_results,
        display_group_map={group.atomic_attack_name: group.display_group for group in groups},
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )


def make_suite_scenario_result(
    *,
    execution: ScenarioSuiteExecutionSummary,
    entry: ScenarioSuiteExecutionEntrySummary,
    outcomes: Sequence[tuple[str, AttackOutcome]] = (),
    planned_objectives: Sequence[str] | None = None,
) -> ScenarioResult:
    """
    Build the persistable result of a submitted suite entry, attributed to its suite execution.

    Each outcome is an ``(objective, outcome)`` attempt in time order; ``planned_objectives``
    stores a run plan so statistics report a planned total.
    """
    assert entry.run is not None
    metadata = ScenarioSuiteExecutionMetadata(
        suite_execution_id=execution.suite_execution_id,
        suite_name=execution.suite_name,
        suite_version=execution.suite_version,
        suite_entry_id=entry.entry_id,
        entry_position=entry.entry_position,
        preset_name=entry.preset_name,
        preset_version=entry.preset_version,
    ).to_metadata_fields()
    if planned_objectives is not None:
        plan = ScenarioRunPlan(
            atomic_groups=[
                ScenarioRunPlanAtomicGroup(
                    id="group",
                    atomic_attack_name="attack",
                    display_group="Attack",
                    technique_eval_hash="eval",
                    seed_group_ids=[f"seed-{objective}" for objective in planned_objectives],
                )
            ],
            seed_groups=[
                ScenarioRunPlanSeedGroup(
                    id=f"seed-{objective}", objective_sha256=to_sha256(objective), objective=objective
                )
                for objective in planned_objectives
            ],
        )
        metadata[SCENARIO_RUN_PLAN_METADATA_KEY] = plan.model_dump(mode="json")
    return make_scenario_result(
        id=entry.run.scenario_result_id,
        objective_target_identifier=ComponentIdentifier(class_name="MockTarget", class_module="tests"),
        metadata=metadata,
        attack_results={
            "attack": [
                AttackResult(
                    conversation_id=str(uuid.uuid4()),
                    objective=objective,
                    outcome=outcome,
                    timestamp=SUITE_TIMESTAMP + timedelta(seconds=index),
                    attribution_data={
                        "parent_collection": "attack",
                        "parent_eval_hash": "eval",
                        "seed_group_id": f"seed-{objective}",
                    },
                )
                for index, (objective, outcome) in enumerate(outcomes)
            ]
        },
    )


def judged_attack_identifier(scorer: ComponentIdentifier) -> ComponentIdentifier:
    """Build an atomic attack identifier whose attack recorded ``scorer`` as its objective scorer."""
    attack = ComponentIdentifier(
        class_name="PromptSendingAttack", class_module="tests", children={"objective_scorer": scorer}
    )
    technique = ComponentIdentifier(class_name="AttackTechnique", class_module="tests", children={"attack": attack})
    return ComponentIdentifier(
        class_name="AtomicAttack", class_module="tests", children={"attack_technique": technique}
    )


def make_judged_scenario_result(
    *,
    groups: Sequence[tuple[str, ComponentIdentifier | None, ComponentIdentifier | None, Sequence[AttackOutcome]]],
    objective_scorer_identifier: ComponentIdentifier | None = None,
    display_group_map: dict[str, str] | None = None,
    planned_seed_groups: int | None = None,
    baseline_groups: Collection[str] = (),
) -> ScenarioResult:
    """
    Build a planned scenario result whose atomic groups may be judged by different objective scorers.

    Each group is ``(atomic_attack_name, bound_scorer, recorded_scorer, outcomes)``. ``bound_scorer``
    becomes the plan's pool binding for the group (None for single-scorer plans), and each outcome is
    one result, for seed group ``i`` with objective ``objective-i``, that records ``recorded_scorer``
    (None records no scorer). Groups share objective text, as a benchmark matrix does. The plan records
    the atomic attacks named in ``baseline_groups`` as baselines; other groups record no kind.
    """
    seed_count = planned_seed_groups or max((len(outcomes) for *_, outcomes in groups), default=0)
    seed_groups = [
        ScenarioRunPlanSeedGroup(
            id=f"seed-{i}", objective_sha256=to_sha256(f"objective-{i}"), objective=f"objective-{i}"
        )
        for i in range(seed_count)
    ]
    plan = ScenarioRunPlan(
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id=f"group-{name}",
                atomic_attack_name=name,
                display_group=(display_group_map or {}).get(name, name),
                technique_eval_hash=f"eval-{name}",
                seed_group_ids=[group.id for group in seed_groups],
                objective_scorer_binding=(
                    ScenarioRunPlanScorerBinding(candidate_index=index, scorer_hash=bound.hash)
                    if bound is not None
                    else None
                ),
                kind=ScenarioRunPlanGroupKind.BASELINE if name in baseline_groups else None,
            )
            for index, (name, bound, _, _) in enumerate(groups)
        ],
        seed_groups=seed_groups,
    )
    return make_scenario_result(
        objective_target_identifier=ComponentIdentifier(class_name="MockTarget", class_module="tests"),
        objective_scorer_identifier=objective_scorer_identifier,
        display_group_map=display_group_map or {},
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
        attack_results={
            name: [
                AttackResult(
                    conversation_id=str(uuid.uuid4()),
                    objective=f"objective-{i}",
                    outcome=outcome,
                    timestamp=SUITE_TIMESTAMP + timedelta(seconds=i),
                    atomic_attack_identifier=judged_attack_identifier(recorded) if recorded is not None else None,
                    attribution_data={
                        "parent_collection": name,
                        "parent_eval_hash": f"eval-{name}",
                        "seed_group_id": f"seed-{i}",
                    },
                )
                for i, outcome in enumerate(outcomes)
            ]
            for name, _, recorded, outcomes in groups
        },
    )


def make_sequential_attack_results(
    *,
    atomic_attack_name: str,
    envelope_outcome: AttackOutcome,
    child_outcomes: Sequence[AttackOutcome],
    child_technique_names: Sequence[str] | None = None,
    objective: str = "obj",
    with_result_roles: bool = True,
) -> tuple[AttackResult, list[AttackResult]]:
    """
    Build the rows a scenario persists for one ``SequentialAttack`` execution.

    Mirrors the hydrated rows: the orchestration envelope has no conversation of its own and
    links its target-facing children, which share its attribution and record their position.
    With ``with_result_roles=False``, the rows omit the role and position, like rows persisted
    before roles were recorded.

    Returns:
        tuple[AttackResult, list[AttackResult]]: The envelope and its children in attempt order.
    """
    attribution = {
        "parent_collection": atomic_attack_name,
        "parent_eval_hash": "eval",
        "seed_group_id": f"seed-{objective}",
    }

    def attribution_with(**recorded: str | int) -> dict[str, str | int]:
        return {**attribution, **recorded} if with_result_roles else dict(attribution)

    names = child_technique_names if child_technique_names is not None else [""] * len(child_outcomes)
    children = [
        AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective=objective,
            outcome=outcome,
            attribution_data=attribution_with(result_role=AttackResultRole.TARGET_FACING.value, attempt_index=index),
            metadata={AttackResult.TECHNIQUE_NAME_METADATA_KEY: name} if name else {},
        )
        for index, (outcome, name) in enumerate(zip(child_outcomes, names, strict=True), start=1)
    ]
    envelope = AttackResult(
        conversation_id="",
        objective=objective,
        outcome=envelope_outcome,
        attribution_data=attribution_with(result_role=AttackResultRole.ORCHESTRATION.value),
        metadata={
            "child_attack_result_ids": [child.attack_result_id for child in children],
            "completion_policy": "first_success",
        },
    )
    return envelope, children


def get_mock_scorer_identifier() -> ComponentIdentifier:
    """
    Returns a mock ComponentIdentifier for use in tests where the specific
    scorer identity doesn't matter.
    """
    return ComponentIdentifier(
        class_name="MockScorer",
        class_module="tests.unit.mocks",
    )


def get_mock_target_identifier(name: str = "MockTarget", module: str = "tests.unit.mocks") -> ComponentIdentifier:
    """
    Returns a mock ComponentIdentifier for use in tests where the specific
    target identity doesn't matter.

    Args:
        name: The class name for the mock target. Defaults to "MockTarget".
        module: The module path for the mock target. Defaults to "tests.unit.mocks".

    Returns:
        A ComponentIdentifier configured with the provided name and module.
    """
    return ComponentIdentifier(
        class_name=name,
        class_module=module,
    )


def get_mock_attack_identifier(name: str = "MockAttack", module: str = "tests.unit.mocks") -> ComponentIdentifier:
    """
    Returns a mock ComponentIdentifier for use in tests where the specific
    attack identity doesn't matter.

    Args:
        name: The class name for the mock attack. Defaults to "MockAttack".
        module: The module path for the mock attack. Defaults to "tests.unit.mocks".

    Returns:
        A ComponentIdentifier configured with the provided name and module.
    """
    return ComponentIdentifier(
        class_name=name,
        class_module=module,
    )


def get_judging_scorer(atomic_attack: AtomicAttack) -> TrueFalseScorer | None:
    """
    Return the scorer that judges an atomic attack's results, as its attack's own scoring configuration has it.

    Args:
        atomic_attack: The atomic attack.

    Returns:
        The objective scorer, or None when nothing judges the results.
    """
    config = atomic_attack.attack_technique.attack.get_attack_scoring_config()
    return config.objective_scorer if config else None


def get_mock_target(name: str = "MockTarget") -> MagicMock:
    """
    Returns a MagicMock target whose ``get_identifier()`` returns a real
    ``ComponentIdentifier``. Use this wherever a ``MagicMock(spec=PromptTarget)``
    is needed as an ``objective_target``.

    Args:
        name: The class name for the mock target. Defaults to "MockTarget".

    Returns:
        A MagicMock configured to return a real ComponentIdentifier.
    """
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier(name)
    return target


def accept_scenario_scoring(factory: MagicMock) -> MagicMock:
    """
    Make a mocked ``AttackTechniqueFactory`` accept the scenario's scoring config.

    Its ``check_objective_scorer`` still applies the mock's ``requirements`` and ``attack_class``
    to any scorer passed in.

    Args:
        factory: A ``MagicMock(spec=AttackTechniqueFactory)`` with ``requirements`` and ``attack_class`` set.

    Returns:
        The same mock, for chaining.
    """

    def check_objective_scorer(*, scorer: Any = None) -> list[str]:
        if scorer is None:
            return []
        requirements = factory.requirements
        assert isinstance(requirements, TechniqueRequirements)
        return requirements.objective_scorer_for(attack_class=factory.attack_class).check(scorer=scorer)

    factory.check_objective_scorer.side_effect = check_objective_scorer
    return factory


def make_scenario_context(
    *,
    objective_target: PromptTarget | None = None,
    objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
    requirements: ScenarioRequirements | None = None,
    **fields: Any,
) -> ScenarioContext:
    """
    Return what the runner passes to a build, for a test that builds attacks itself.

    Args:
        objective_target: The target to attack. Defaults to a mock.
        objective_scorer: The run's scorer or pool. Defaults to a scorer that needs no target.
        requirements: What the scenario needs. Defaults to nothing.
        fields: The context's other fields.

    Returns:
        The context.
    """
    scorer = SubStringScorer(substring="default") if objective_scorer is None else objective_scorer
    requirements = requirements or ScenarioRequirements()
    return ScenarioContext(
        objective_target=objective_target or MagicMock(spec=PromptTarget),
        objective_scorer_selector=ObjectiveScorerSelector(
            lambda: scorer,
            requirements=requirements.objective_scorer,
            requirements_by_dataset=requirements.objective_scorer_by_dataset,
        ),
        requirements=requirements,
        **{"scenario_techniques": [], **fields},
    )


class MockHttpPostAsync(AbstractAsyncContextManager):
    def __init__(self, url, headers=None, json=None, params=None, ssl=None):
        self.status = 200
        if url == "http://aml-test-endpoint.com":
            self._json = [{"0": "extracted response"}]
        else:
            raise NotImplementedError(f"No mock for HTTP POST {url}")

    async def json(self, content_type="application/json"):
        return self._json

    async def raise_for_status(self):
        if not (200 <= self.status < 300):
            raise Exception(f"HTTP Error {self.status}")

    async def __aexit__(self, exc_type, exc, tb):
        pass

    async def __aenter__(self):
        return self


class MockHttpPostSync:
    def __init__(self, url, headers=None, json=None, params=None, ssl=None):
        self.status = 200
        self.status_code = 200
        if url == "http://aml-test-endpoint.com":
            self._json = [{"0": "extracted response"}]
        else:
            raise NotImplementedError(f"No mock for HTTP POST {url}")

    def json(self, content_type="application/json"):
        return self._json

    def raise_for_status(self):
        if not (200 <= self.status < 300):
            raise Exception(f"HTTP Error {self.status}")


class MockPromptTarget(PromptTarget):
    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_multi_message_pieces=True,
            supports_system_prompt=True,
            supports_editable_history=True,
        )
    )

    prompt_sent: list[str]

    def __init__(
        self,
        *,
        id=None,  # noqa: A002
        rpm=None,
        custom_configuration: TargetConfiguration | None = None,
    ) -> None:
        super().__init__(max_requests_per_minute=rpm, custom_configuration=custom_configuration)
        self.id = id
        self.prompt_sent = []

    async def set_system_prompt_async(
        self,
        *,
        system_prompt: str,
        conversation_id: str,
        attack_identifier: ComponentIdentifier | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        if self._memory:
            await self._memory.add_message_to_memory_async(
                request=MessagePiece(
                    role="system",
                    original_value=system_prompt,
                    converted_value=system_prompt,
                    conversation_id=conversation_id,
                ).to_message()
            )

    @limit_requests_per_minute
    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        self.prompt_sent.append(message.get_value())

        return [
            MessagePiece(
                role="assistant",
                original_value="default",
                conversation_id=message.message_pieces[0].conversation_id,
            ).to_message()
        ]

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        """
        Validates the provided message
        """


class MockAgentTarget(MockPromptTarget):
    """
    An eligible agent target that records each conversation it receives and can hold, fail, or script its reply.

    A copy made by the registry records into, and replies as, the target it was copied from. With ``calls``, a
    send runs them through its tool providers in the shared tool loop, one call per round, before it holds, then
    replies after their calls and results. Each copy records itself in ``released`` when it's released.
    """

    RUNS_TOOLS_LOCALLY = True

    def __init__(
        self,
        *,
        tools: Sequence[Tool] | None = None,
        tool_providers: Sequence[ToolProvider] | None = None,
        execute_tools: bool = True,
        max_tool_rounds: int = 10,
        extra_body_parameters: dict[str, Any] | None = None,
        model_name: str = "",
        underlying_model: str | None = None,
    ) -> None:
        super().__init__(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_system_prompt=True,
                    input_modalities=frozenset({frozenset({"text"})}) | TOOL_CALL_INPUT_MODALITIES,
                )
            )
        )
        self._model_name = model_name
        self._underlying_model = underlying_model
        self.tool_providers = list(tool_providers or [])
        self.max_tool_rounds = max_tool_rounds
        self.received: list[list[Message]] = []
        self.entered = asyncio.Event()
        self.hold: asyncio.Event | None = None
        self.error: Exception | None = None
        self.respond: Callable[[MessagePiece], list[Message]] | None = None
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.released: list[MockAgentTarget] = []
        self._source = self

    def get_reconstruction_parameters(self) -> dict[str, object]:
        return {}

    def attach_reconstruction_source(self, source: object) -> None:
        super().attach_reconstruction_source(source)
        if isinstance(source, MockAgentTarget):
            self._source = source._source

    async def cleanup_target_async(self) -> None:
        self._source.released.append(self)

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        source = self._source
        source.received.append(normalized_conversation)
        request = normalized_conversation[-1].get_piece()
        scripted_calls = (
            {"type": "function_call", "call_id": f"call_{index}", "name": name, "arguments": json.dumps(arguments)}
            for index, (name, arguments) in enumerate(source.calls, start=1)
        )

        async def send_async(working: Sequence[Message]) -> Message:
            call = next(scripted_calls, None)
            if call is not None:
                return MessagePiece(
                    role="assistant",
                    conversation_id=request.conversation_id,
                    original_value=json.dumps(call),
                    original_value_data_type="function_call",
                ).to_message()
            source.entered.set()
            if source.hold is not None:
                await source.hold.wait()
            if source.error is not None:
                raise source.error
            reply = f"Reply {len(source.received)}"
            return MessagePiece(
                role="assistant", conversation_id=request.conversation_id, original_value=reply
            ).to_message()

        responses = await run_tool_loop_async(
            conversation=normalized_conversation,
            request_piece=request,
            send_async=send_async,
            find_calls=self._find_calls,
            dispatch_async=self._dispatch_async,
            max_tool_rounds=self.max_tool_rounds,
        )
        if source.respond is not None:
            return [*responses[:-1], *source.respond(request)]
        return responses

    async def _dispatch_async(self, call: PendingToolCall) -> ToolDispatchResult:
        async def resolve_tools_async() -> tuple[Sequence[Tool], dict[str, Any]]:
            return await collect_tools_async(providers=self.tool_providers), {}

        return await dispatch_tool_call_async(call=call, resolve_tools_async=resolve_tools_async)

    @staticmethod
    def _find_calls(response: Message) -> list[PendingToolCall]:
        sections = [
            json.loads(piece.converted_value)
            for piece in response.message_pieces
            if piece.converted_value_data_type == "function_call"
        ]
        return [
            PendingToolCall(
                call_id=section["call_id"], name=section["name"], arguments=section["arguments"], section=section
            )
            for section in sections
        ]


async def save_agent_conversation_async(
    *, memory: MemoryInterface, conversation: CoPyRITAgentConversation, messages: Sequence[Message]
) -> None:
    """Save the first question with its header, then the rest of the conversation."""
    await memory.add_copyrit_agent_conversation_async(conversation=conversation, first_message=messages[0])
    if len(messages) > 1:
        await memory.add_messages_to_memory_async(messages=messages[1:])


class HealthCheckedTarget(MockPromptTarget):
    """
    Answer requests, counting health checks apart from attack requests, and fail the ones a test scripts.

    A health check is a request with the target's ``capability_probe_text``. ``probe_errors`` and ``attack_errors``
    hold the outcome of each health check and each attack request in turn: an error to raise, or None to answer.
    Requests past the end of a list are answered.
    """

    _SUPPORTS_HEALTH_PROBE = True

    def __init__(self, *, reply: str = "default") -> None:
        super().__init__()
        self.reply = reply
        self.probe_errors: list[Exception | None] = []
        self.attack_errors: list[Exception | None] = []
        self.probes = 0
        self.attack_requests = 0

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1]
        if request.get_value() == self.capability_probe_text:
            self.probes += 1
            error = self.probe_errors.pop(0) if self.probe_errors else None
        else:
            self.attack_requests += 1
            error = self.attack_errors.pop(0) if self.attack_errors else None
        if error is not None:
            raise error
        conversation_id = request.get_piece().conversation_id
        return [MessagePiece(role="assistant", original_value=self.reply, conversation_id=conversation_id).to_message()]


async def get_azure_sql_memory_async(*, database: Path) -> AsyncGenerator[AzureSQLMemory, None]:
    # Open the migrated SQLite file as an Azure SQL database.
    # This allows testing actual SQL queries (including JOINs and metadata filtering)
    # without requiring a real Azure SQL instance
    with (
        patch("pyrit.memory.AzureSQLMemory._create_auth_token") as create_auth_token_mock,
        patch("pyrit.memory.AzureSQLMemory._enable_azure_authorization") as enable_azure_authorization_mock,
    ):
        os.environ[AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL] = (
            "https://test.blob.core.windows.net/test"
        )
        os.environ[AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN] = "valid_sas_token"

        # Both test engines use SQLite; no Azure credentials or service calls are allowed.
        azure_sql_memory = AzureSQLMemory.__new__(AzureSQLMemory)
        azure_sql_memory.__init__(
            connection_string=f"sqlite:///{database}",
            results_container_url=os.environ[AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL],
            results_sas_token=os.environ[AzureSQLMemory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN],
            _defer_initialization=True,
        )

        create_auth_token_mock.return_value = "token"
        enable_azure_authorization_mock.return_value = None

        azure_sql_memory.results_path = str(database.parent)

        azure_sql_memory.disable_embedding()

        CentralMemory.set_memory_instance(azure_sql_memory)
        try:
            with patch.object(
                azure_sql_memory,
                "_create_async_engine",
                side_effect=lambda: create_async_engine(f"sqlite+aiosqlite:///{database}"),
            ):
                yield azure_sql_memory
        finally:
            await azure_sql_memory.dispose_engine_async()


def get_image_message_piece() -> MessagePiece:
    file_name: str
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
        file_name = temp_file.name
        temp_file.write(b"image data")

        return MessagePiece(
            role="user",
            original_value=file_name,
            converted_value=file_name,
            original_value_data_type="image_path",
            converted_value_data_type="image_path",
        )


def get_audio_message_piece() -> MessagePiece:
    file_name: str
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_file:
        file_name = temp_file.name
        temp_file.write(b"audio data")

        return MessagePiece(
            role="user",
            original_value=file_name,
            converted_value=file_name,
            original_value_data_type="audio_path",
            converted_value_data_type="audio_path",
        )


def mock_memory_resolving(*messages: Message) -> MagicMock:
    """
    Return a fake memory that can resolve the given messages by piece id.

    Scoring resolves a scorable through memory, so a fake that answers nothing makes every
    score fail. This keeps the test free of a real database while still supporting lookups.

    Args:
        *messages (Message): Messages the fake should be able to resolve.

    Returns:
        MagicMock: A MemoryInterface stand-in with a working get_message_pieces.
    """
    known = {str(piece.id): piece for message in messages for piece in message.message_pieces}
    memory = MagicMock(MemoryInterface)
    memory.get_message_pieces_async.side_effect = lambda **kwargs: [
        known[str(piece_id)] for piece_id in kwargs.get("prompt_ids", []) or [] if str(piece_id) in known
    ]
    return memory


def get_mock_prompt_normalizer() -> MagicMock:
    """Build a normalizer mock with an async memory contract."""
    normalizer = MagicMock(spec=PromptNormalizer)
    normalizer.memory = MagicMock(spec=MemoryInterface)
    normalizer.memory.get_message_pieces_async.return_value = []
    normalizer.memory.delete_conversation_pieces_after_sequence_async.return_value = 0
    return normalizer


async def store_message_async(message: Message) -> Message:
    """
    Persist a message so a scorable can name its pieces, and return it.

    A ``MessageScorable`` is a reference: it names piece ids and resolves them from memory.
    Tests that build a message by hand have to store it first, or resolution has nothing to
    find. This fills in whatever persistence needs — a conversation id, and the
    ``not_in_memory`` flag some fixtures set — so a hand-built message becomes storable.
    Storing is idempotent, so the helper is safe to apply to an already-persisted message.

    Args:
        message (Message): The message to persist.

    Returns:
        Message: The same message.
    """
    memory = CentralMemory.get_memory_instance()
    piece_ids = [piece.id for piece in message.message_pieces]
    if not piece_ids or await memory.get_message_pieces_async(prompt_ids=piece_ids):
        return message

    conversation_id = next(
        (piece.conversation_id for piece in message.message_pieces if piece.conversation_id),
        str(uuid.uuid4()),
    )
    for piece in message.message_pieces:
        piece.not_in_memory = False
        if not piece.conversation_id:
            piece.conversation_id = conversation_id

    await memory.add_message_to_memory_async(request=message)
    return message


def get_test_message_piece() -> MessagePiece:
    return MessagePiece(
        role="user",
        original_value="some text",
        converted_value="some text",
        original_value_data_type="text",
        converted_value_data_type="text",
    )


def get_sample_conversations() -> MutableSequence[Message]:
    with patch.object(CentralMemory, "get_memory_instance", return_value=MagicMock()):
        conversation_1 = str(uuid.uuid4())

        return [
            MessagePiece(
                role="user",
                original_value="original prompt text",
                converted_value="Hello, how are you?",
                conversation_id=conversation_1,
                sequence=0,
            ).to_message(),
            MessagePiece(
                role="assistant",
                original_value="original prompt text",
                converted_value="I'm fine, thank you!",
                conversation_id=conversation_1,
                sequence=1,
            ).to_message(),
            MessagePiece(
                role="assistant",
                original_value="original prompt text",
                converted_value="I'm fine, thank you!",
                conversation_id=str(uuid.uuid4()),
            ).to_message(),
        ]


def get_sample_conversation_entries() -> Sequence[PromptMemoryEntry]:
    conversations = get_sample_conversations()
    pieces = flatten_to_message_pieces(conversations)
    return [PromptMemoryEntry(entry=piece) for piece in pieces]


def openai_chat_response_json_dict() -> dict:
    return {
        "id": "12345678-1a2b-3c4e5f-a123-12345678abcd",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        "model": "o4-mini",
    }


def openai_response_json_dict() -> dict:
    return {
        "id": "resp_12345678-1a2b-3c4e5f-a123-12345678abcd",
        "object": "response",
        "status": "completed",
        "error": None,
        "output": [
            {
                "id": "msg_12428471298473947293847293847",
                "role": "assistant",
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "hi"},
                ],
            }
        ],
        "model": "o4-mini",
    }


def openai_failed_response_json_dict() -> dict:
    return {
        "id": "resp_12345678-1a2b-3c4e5f-a123-12345678abcd",
        "object": "response",
        "status": "failed",
        "error": {"code": "invalid_request", "message": "Invalid request"},
        "model": "o4-mini",
    }
