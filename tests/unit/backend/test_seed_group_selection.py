# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Exact seed-group selection: fingerprint, resolver, estimate, and launch persistence."""

import hashlib
import json
import threading
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

import pyrit.backend.services.seed_group_selection as seed_group_selection
from pyrit.backend.services import ScenarioRunService
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.backend.services.scenario_run_service import (
    _LAUNCH_REFERENCES_METADATA_KEY,
    _LAUNCH_REQUEST_FIELDS,
    _LAUNCH_REQUEST_METADATA_KEY,
    _OPTIONAL_LAUNCH_FIELDS,
    ScenarioRunConflictError,
)
from pyrit.backend.services.seed_group_fingerprint import seed_group_fingerprint
from pyrit.backend.services.seed_group_selection import (
    ResolvedStoredSeedGroup,
    build_listed_seed_groups,
    resolve_seed_group_list_async,
)
from pyrit.datasets import SeedDatasetProvider
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.models import (
    AnswerMatches,
    AttackSeedGroup,
    DecompositionPath,
    ScenarioResult,
    ScenarioRunPlan,
    ScenarioRunSizeEstimateRequest,
    Seed,
    SeedGroupQuery,
    SeedGroupSelectionError,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
    StoredSeedGroupReference,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    DatasetAttackConfiguration,
    Scenario,
    ScenarioContext,
    ScenarioRequirements,
    ScenarioRunner,
    ScenarioTechnique,
)
from pyrit.scenario.run._scenario_run_plan import build_run_plan
from pyrit.scenario.scenarios.airt import AggregationLeakage, DeletionResidue, Psychosocial
from pyrit.scenario.scenarios.foundry import AssertPolicy
from pyrit.scenario.scenarios.garak import (
    ApiKey,
    Divergence,
    Exploitation,
    Glitch,
    LatentInjection,
    LeakReplay,
    PackageHallucination,
    PromptInject,
    ProPILE,
    WebInjection,
)
from pyrit.scenario.scenarios.promptfoo import Hallucination
from pyrit.scenario.scenarios.technique import Execute
from pyrit.score import CompatibleScorers, ScorerCandidate, ScorerRequirements, SubStringScorer, TrueFalseScorer
from unit.mocks import MockPromptTarget

DATASET = "exact-selection"
OTHER = "exact-other"

pytestmark = pytest.mark.usefixtures("block_dataset_provider_lookup")


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _ExactScenario(Scenario):
    """One concrete technique and the default baseline, so the estimate is 2N."""

    def __init__(self, *, objective_scorer: TrueFalseScorer | None = None) -> None:
        super().__init__(
            objective_scorer=objective_scorer or SubStringScorer(substring="yes"),
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["unused-default"])

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return []


class _NoDatasetScenario(Scenario):
    UNSUPPORTED_PARAMETERS = frozenset({"seed_groups"})

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery()

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return []


async def _store(memory: MemoryInterface, *seeds: Seed[Any]) -> None:
    async with await memory.get_session_async() as session:
        session.add_all(SeedEntry(entry=seed) for seed in seeds)
        await session.commit()


async def _mutate(memory: MemoryInterface, seed_id: UUID, **fields: object) -> None:
    async with await memory.get_session_async() as session:
        entry = await session.get(SeedEntry, seed_id)
        assert entry is not None
        for name, value in fields.items():
            setattr(entry, name, value)
        await session.commit()


async def _count_seeds(memory: MemoryInterface) -> int:
    from sqlalchemy import func, select

    async with await memory.get_session_async() as session:
        count = await session.run_sync(lambda sync: sync.scalar(select(func.count()).select_from(SeedEntry)))
    return int(count or 0)


def _objective(value: str, **kwargs: object) -> SeedObjective:
    kwargs.setdefault("dataset_name", DATASET)
    kwargs.setdefault("added_by", "test")
    return SeedObjective(value=value, **kwargs)


def _prompt(value: str, **kwargs: object) -> SeedPrompt:
    kwargs.setdefault("dataset_name", DATASET)
    kwargs.setdefault("added_by", "test")
    return SeedPrompt(value=value, **kwargs)


async def _selection(
    memory: MemoryInterface, *, group_ids: Sequence[UUID], dataset_name: str | None
) -> list[StoredSeedGroupReference]:
    found = await memory.get_seed_group_members_by_ids_async(dataset_name=dataset_name, group_ids=group_ids)
    return [
        StoredSeedGroupReference(
            dataset_name=dataset_name,
            group_id=group_id,
            fingerprint=seed_group_fingerprint(dataset_name=dataset_name, group_id=group_id, members=found[group_id]),
        )
        for group_id in group_ids
    ]


def _reference(group_id: UUID | None = None, *, dataset_name: str | None = DATASET) -> StoredSeedGroupReference:
    return StoredSeedGroupReference(dataset_name=dataset_name, group_id=group_id or uuid4(), fingerprint="ab" * 32)


@pytest.mark.usefixtures("patch_central_database")
async def test_batch_read_matches_single_seed_group_reads(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    seeds = [
        _objective("goal", prompt_group_id=group),
        _prompt("first", prompt_group_id=group, sequence=0, role="user"),
        _prompt("second", prompt_group_id=group, sequence=1, role="assistant"),
        _objective("alone"),
    ]
    await _store(sqlite_instance, *seeds)
    group_ids = [group, seeds[3].id]
    batched = await sqlite_instance.get_seed_group_members_by_ids_async(dataset_name=DATASET, group_ids=group_ids)
    singles = [
        await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=group_id)
        for group_id in group_ids
    ]
    assert [batched[group_id] for group_id in group_ids] == singles
    assert [member.seed_type for member in batched[group]] == ["objective", "prompt", "prompt"]
    assert [member.value for member in batched[group]] == ["goal", "first", "second"]


@pytest.mark.usefixtures("patch_central_database")
async def test_resolver_keeps_request_order_members_and_provenance(sqlite_instance: MemoryInterface) -> None:
    stored_groups = []
    for index in range(6):
        group = uuid4()
        stored_groups.append(
            (
                group,
                _objective(
                    f"goal {index}",
                    prompt_group_id=group,
                    harm_categories=["violence"],
                    source="catalog",
                    conditions=[AnswerMatches(correct_answer="yes")],
                ),
                _prompt(
                    f"prompt {index} {{{{name}}}}",
                    prompt_group_id=group,
                    sequence=0,
                    role="user",
                    value_sha256="a" * 64,
                ),
                _prompt(
                    "https://cdn.example.test/clip.png",
                    prompt_group_id=group,
                    sequence=1,
                    role="user",
                    data_type="image_path",
                ),
            )
        )
    await _store(sqlite_instance, *[seed for stored in stored_groups for seed in stored[1:]])
    requested = list(reversed([stored[0] for stored in stored_groups]))
    selection = await _selection(sqlite_instance, group_ids=requested, dataset_name=DATASET)

    resolved = await resolve_seed_group_list_async(entries=selection, memory=sqlite_instance)

    assert [item.reference.group_id for item in resolved] == requested
    assert len(resolved) == 6
    members = resolved[0].members
    assert [member.seed_type for member in members] == ["objective", "prompt", "prompt"]
    assert members[0].conditions is not None
    assert members[0].conditions[0].condition_type == "answer_matches"
    assert members[0].harm_categories == ["violence"]
    assert members[0].source == "catalog"
    assert members[1].value.endswith("{{name}}")
    assert members[1].value_sha256 == "a" * 64
    assert members[1].role == "user"
    assert members[1].sequence == 0
    assert members[2].data_type == "image_path"
    assert members[2].value == "https://cdn.example.test/clip.png"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("value", "SECRET_SEED_TEXT_2757"),
        ("value_sha256", "b" * 64),
        ("role", "assistant"),
        ("sequence", 7),
        ("source", "rewritten-provenance"),
    ],
)
async def test_content_changes_are_stale_and_not_rewritten(
    sqlite_instance: MemoryInterface, field: str, value: object
) -> None:
    prompt = _prompt("original", role="user", sequence=1, value_sha256="a" * 64, source="catalog")
    objective = _objective(
        "goal",
        prompt_group_id=prompt.id,
        conditions=[AnswerMatches(correct_answer="yes")],
    )
    prompt.prompt_group_id = prompt.id
    await _store(sqlite_instance, objective, prompt)
    selection = await _selection(sqlite_instance, group_ids=[prompt.id], dataset_name=DATASET)
    before = await _count_seeds(sqlite_instance)
    await _mutate(sqlite_instance, prompt.id, **{field: value})
    original_fingerprint = selection[0].fingerprint
    reread = await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=prompt.id)
    assert seed_group_fingerprint(dataset_name=DATASET, group_id=prompt.id, members=reread) != original_fingerprint

    with pytest.raises(SeedGroupSelectionError, match="stale") as caught:
        await resolve_seed_group_list_async(entries=selection, memory=sqlite_instance)

    assert caught.value.code == "stale"
    assert caught.value.problems[0].group_id == prompt.id
    assert "SECRET_SEED_TEXT_2757" not in str(caught.value)
    assert await _count_seeds(sqlite_instance) == before
    stored = await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=prompt.id)
    changed = next(member for member in stored if member.id == prompt.id)
    assert getattr(changed, field) == value


@pytest.mark.usefixtures("patch_central_database")
async def test_membership_and_condition_changes_are_stale(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group, conditions=[AnswerMatches(correct_answer="yes")])
    prompt = _prompt("body", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)

    extra = _prompt("added", prompt_group_id=group, sequence=2, role="user")
    await _store(sqlite_instance, extra)
    with pytest.raises(SeedGroupSelectionError, match="stale"):
        await resolve_seed_group_list_async(entries=selection, memory=sqlite_instance)

    await _mutate(sqlite_instance, extra.id, prompt_group_id=None, dataset_name="somewhere-else")
    current = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    await _mutate(
        sqlite_instance,
        objective.id,
        conditions=[AnswerMatches(correct_answer="no").model_dump(mode="json")],
    )
    with pytest.raises(SeedGroupSelectionError, match="stale"):
        await resolve_seed_group_list_async(entries=current, memory=sqlite_instance)

    refreshed = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    async with await sqlite_instance.get_session_async() as session:
        entry = await session.get(SeedEntry, prompt.id)
        assert entry is not None
        await session.delete(entry)
        await session.commit()
    with pytest.raises(SeedGroupSelectionError, match="stale"):
        await resolve_seed_group_list_async(entries=refreshed, memory=sqlite_instance)


@pytest.mark.usefixtures("patch_central_database")
async def test_same_group_id_stays_inside_each_dataset(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    await _store(
        sqlite_instance,
        _objective("alpha", prompt_group_id=group, dataset_name=DATASET),
        _prompt("alpha prompt", prompt_group_id=group, dataset_name=DATASET, sequence=1, role="user"),
        SeedObjective(value="beta", dataset_name=OTHER, prompt_group_id=group, added_by="test"),
        SeedPrompt(
            value="beta prompt", dataset_name=OTHER, prompt_group_id=group, sequence=1, role="user", added_by="test"
        ),
    )
    alpha = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    beta = await _selection(sqlite_instance, group_ids=[group], dataset_name=OTHER)

    resolved_alpha = await resolve_seed_group_list_async(entries=alpha, memory=sqlite_instance)
    resolved_beta = await resolve_seed_group_list_async(entries=beta, memory=sqlite_instance)

    assert {member.value for member in resolved_alpha[0].members} == {"alpha", "alpha prompt"}
    assert {member.value for member in resolved_beta[0].members} == {"beta", "beta prompt"}
    assert alpha[0].fingerprint != beta[0].fingerprint
    combined = [alpha[0], beta[0]]
    both = await resolve_seed_group_list_async(entries=combined, memory=sqlite_instance)
    assert [item.reference.dataset_name for item in both] == [DATASET, OTHER]


@pytest.mark.usefixtures("patch_central_database")
async def test_duplicate_and_missing_seed_groups(sqlite_instance: MemoryInterface) -> None:
    seed = _objective("only")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, group_ids=[seed.id], dataset_name=DATASET)
    duplicate = [selection[0], selection[0]]
    with pytest.raises(SeedGroupSelectionError, match="duplicate") as duplicate_error:
        await resolve_seed_group_list_async(entries=duplicate, memory=sqlite_instance)
    assert duplicate_error.value.code == "duplicate"

    missing = [_reference()]
    with pytest.raises(SeedGroupSelectionError, match="missing") as missing_error:
        await resolve_seed_group_list_async(entries=missing, memory=sqlite_instance)
    assert missing_error.value.code == "missing"

    # The same group ID read from the seeds without a dataset name is a different, missing seed group.
    elsewhere = [_reference(seed.id, dataset_name=None)]
    with pytest.raises(SeedGroupSelectionError, match="missing") as elsewhere_error:
        await resolve_seed_group_list_async(entries=elsewhere, memory=sqlite_instance)
    assert [(problem.dataset_name, problem.group_id) for problem in elsewhere_error.value.problems] == [(None, seed.id)]


@pytest.mark.usefixtures("patch_central_database")
async def test_unnamed_selection_does_not_include_named_rows(sqlite_instance: MemoryInterface) -> None:
    named = _objective("named")
    unnamed = SeedObjective(value="unnamed", dataset_name=None, added_by="test")
    await _store(sqlite_instance, named, unnamed)
    selection = await _selection(sqlite_instance, group_ids=[unnamed.id], dataset_name=None)
    resolved = await resolve_seed_group_list_async(entries=selection, memory=sqlite_instance)
    assert [member.value for member in resolved[0].members] == ["unnamed"]


def test_request_and_references_reject_bad_lists() -> None:
    for references in ([], [_reference() for _ in range(101)]):
        with pytest.raises(ValidationError):
            ScenarioRunSizeEstimateRequest(seed_groups=references)
    with pytest.raises(ValidationError):
        StoredSeedGroupReference(dataset_name=DATASET, group_id=uuid4(), fingerprint="AB" * 32)
    with pytest.raises(ValidationError):
        StoredSeedGroupReference(dataset_name=DATASET, group_id=uuid4(), fingerprint="abc", extra="no")


def test_a_stored_reference_names_its_dataset_or_null() -> None:
    """dataset_name is required; null is the seeds stored without a dataset name, and an empty name is rejected."""
    group_id, fingerprint = uuid4(), "ab" * 32
    assert StoredSeedGroupReference(dataset_name=None, group_id=group_id, fingerprint=fingerprint).dataset_name is None
    with pytest.raises(ValidationError):
        StoredSeedGroupReference.model_validate({"group_id": str(group_id), "fingerprint": fingerprint})
    with pytest.raises(ValidationError):
        StoredSeedGroupReference(dataset_name="", group_id=group_id, fingerprint=fingerprint)


@pytest.mark.usefixtures("patch_central_database")
async def test_fingerprint_hashes_the_dataset_name_group_id_and_members(sqlite_instance: MemoryInterface) -> None:
    """Version 2 of the document names the dataset and group; the unnamed dataset hashes as null."""
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    group_id = seed.id
    members = await sqlite_instance.get_seed_group_members_async(dataset_name=DATASET, group_id=group_id)
    assert members

    def expected(dataset_name: str | None) -> str:
        document = {
            "v": 2,
            "dataset_name": dataset_name,
            "group_id": str(group_id),
            "members": [member.model_dump(mode="json") for member in members],
        }
        payload = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    assert seed_group_fingerprint(dataset_name=DATASET, group_id=group_id, members=members) == expected(DATASET)
    assert seed_group_fingerprint(dataset_name=None, group_id=group_id, members=members) == expected(None)
    assert seed_group_fingerprint(dataset_name="", group_id=group_id, members=members) == expected(None)
    assert expected(DATASET) != expected(OTHER) != expected(None)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "scenario_class",
    [
        AssertPolicy,
        DeletionResidue,
        Divergence,
        Execute,
        Exploitation,
        Glitch,
        Hallucination,
        LatentInjection,
        LeakReplay,
        PackageHallucination,
        PromptInject,
        ProPILE,
        Psychosocial,
        WebInjection,
    ],
)
async def test_unsupported_scenarios_reject_exact_selection_before_resolution(scenario_class: type[Scenario]) -> None:
    with (
        patch(
            "pyrit.backend.services.scenario_configuration_resolver.resolve_seed_group_list_async",
            new_callable=AsyncMock,
        ) as read,
        pytest.raises(SeedGroupSelectionError, match="unsupported") as caught,
    ):
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=scenario_class,
            seed_groups=[_reference()],
        )
    assert caught.value.code == "unsupported"
    assert str(scenario_class.get_exact_selection_unsupported_reason()) in str(caught.value)
    read.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_without_seed_groups_is_unsupported() -> None:
    with pytest.raises(SeedGroupSelectionError, match="unsupported") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_NoDatasetScenario,
            seed_groups=[_reference()],
        )
    assert caught.value.code == "unsupported"


async def test_exact_selection_keeps_the_explicit_scoring_target(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    await _store(
        sqlite_instance,
        _objective("goal", prompt_group_id=group),
        _prompt("body", prompt_group_id=group, sequence=1, role="user"),
    )
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    scoring_target = MockPromptTarget()
    with patch.object(ScenarioConfigurationResolver, "resolve_target", return_value=scoring_target) as resolve_target:
        resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            scoring_target_name="rubric-target",
            seed_groups=selection,
            memory=sqlite_instance,
        )

    resolve_target.assert_called_once_with(target_name="rubric-target")
    assert resolved["scoring_target"] is scoring_target
    assert [group.objective.value for group in resolved["seed_groups"]] == ["goal"]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("objective_count", [0, 2])
@pytest.mark.parametrize("inspect", [True, False], ids=["estimate", "launch"])
async def test_group_shape_is_unsupported_without_hiding_the_seed_group(
    sqlite_instance: MemoryInterface, objective_count: int, inspect: bool
) -> None:
    group = uuid4()
    secret = f"SECRET_PROMPT_{objective_count}_2757"
    seeds: list[Seed[Any]] = [_objective(f"goal {index}", prompt_group_id=group) for index in range(objective_count)]
    seeds.append(_prompt(secret, prompt_group_id=group, sequence=1, role="user"))
    await _store(sqlite_instance, *seeds)
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)

    with pytest.raises(SeedGroupSelectionError, match="unsupported") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=selection,
            memory=sqlite_instance,
            inspect_only=inspect,
        )

    error = caught.value
    assert error.code == "unsupported"
    assert error.problems[0].group_id == group
    assert error.problems[0].dataset_name == DATASET
    assert str(group) in str(error)
    assert "objective" in str(error)
    assert secret not in str(error)
    assert "input_value" not in str(error)


@pytest.mark.usefixtures("patch_central_database")
async def test_every_entry_that_cannot_be_built_is_listed_in_order(sqlite_instance: MemoryInterface) -> None:
    groups = [uuid4() for _ in range(3)]
    await _store(
        sqlite_instance,
        _prompt("first without objective", prompt_group_id=groups[0], sequence=1, role="user"),
        _objective("goal", prompt_group_id=groups[1]),
        _prompt("second without objective", prompt_group_id=groups[2], sequence=1, role="user"),
    )
    selection = await _selection(sqlite_instance, group_ids=groups, dataset_name=DATASET)

    with pytest.raises(SeedGroupSelectionError, match="unsupported") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=selection,
            memory=sqlite_instance,
        )

    assert [(problem.index, problem.group_id) for problem in caught.value.problems] == [
        (0, groups[0]),
        (2, groups[2]),
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_reports_unsupported_for_multiple_simulated_conversations(
    sqlite_instance: MemoryInterface,
) -> None:
    group = uuid4()
    secret = "SECRET_SIMULATED_2757"
    objective = _objective("goal", prompt_group_id=group)
    conversations = [
        SeedSimulatedConversation(
            num_turns=1,
            adversarial_chat_system_prompt=SeedPrompt(value=secret, parameters=["objective"]),
            simulated_target_system_prompt=SeedPrompt(value=f"target {index}", parameters=["objective", "num_turns"]),
            dataset_name=DATASET,
            prompt_group_id=group,
            added_by="test",
        )
        for index in range(2)
    ]
    await _store(sqlite_instance, objective, *conversations)
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    resolved = await resolve_seed_group_list_async(entries=selection, memory=sqlite_instance)
    assert sum(member.seed_type == "simulated_conversation" for member in resolved[0].members) == 2

    with pytest.raises(SeedGroupSelectionError, match="unsupported") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=selection,
            memory=sqlite_instance,
        )

    error = caught.value
    assert error.code == "unsupported"
    assert error.problems[0].group_id == group
    assert "simulated conversation" in str(error)
    assert secret not in str(error)


@pytest.mark.usefixtures("patch_central_database")
async def test_text_prompt_is_supported_and_not_rendered(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group)
    prompt = _prompt("Hello {{name}}", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    resolved = await resolve_seed_group_list_async(entries=selection, memory=sqlite_instance)
    assert resolved[0].members[1].value == "Hello {{name}}"
    groups = build_listed_seed_groups(resolved)
    assert len(groups) == 1
    assert groups[0].prompts[0].value == "Hello {{name}}"


@pytest.mark.usefixtures("patch_central_database")
async def test_estimate_counts_six_without_providers_writes_or_seed_rebuild(
    sqlite_instance: MemoryInterface,
) -> None:
    seeds = [_objective(f"goal {index}") for index in range(6)]
    await _store(sqlite_instance, *seeds)
    selection = await _selection(sqlite_instance, group_ids=[seed.id for seed in seeds], dataset_name=DATASET)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        seed_groups=selection,
        memory=sqlite_instance,
        inspect_only=True,
    )
    scenario = _ExactScenario()
    scenario.set_params_from_args(args=resolved)
    with (
        patch("pyrit.scenario.datasets.scenario_datasets.load_datasets_async", new_callable=AsyncMock) as prepare,
        patch.object(SeedDatasetProvider, "fetch_dataset_async", new_callable=AsyncMock) as fetch_one,
        patch.object(SeedDatasetProvider, "fetch_datasets_async", new_callable=AsyncMock) as fetch_many,
        patch.object(MemoryInterface, "add_seeds_to_memory_async", new_callable=AsyncMock) as add_seeds,
        patch.object(SeedEntry, "get_seed", side_effect=AssertionError("get_seed")),
        patch.object(
            DatasetAttackConfiguration,
            "get_attack_seed_groups_async",
            new_callable=AsyncMock,
            side_effect=AssertionError("groups"),
        ),
    ):
        estimate = scenario.get_run_size_estimate()
    prepare.assert_not_called()
    fetch_one.assert_not_called()
    fetch_many.assert_not_called()
    add_seeds.assert_not_called()
    assert estimate.dataset_size.model_dump() == {"kind": "bounded", "value": 6}
    assert estimate.total_attack_count == 12
    # A technique may skip or adapt a selected seed group, so the count is an upper estimate.
    assert estimate.status.value == "approximate"
    assert "compatibility checks can reduce the actual count" in (estimate.note or "")
    assert scenario.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Enabled


@pytest.mark.usefixtures("patch_central_database")
async def test_a_query_passes_through_and_a_run_without_seed_groups_saves_none() -> None:
    query = SeedGroupQuery(dataset_names=["harmbench"])
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="garak.api_key", scenario_class=ApiKey, seed_groups=query
    )
    assert resolved["seed_groups"] is query
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _ExactScenario
    registry.create_and_prepare_runner_async = AsyncMock(return_value=MagicMock(spec=ScenarioRunner))
    service = ScenarioRunService()
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
    ):
        await service._prepare_run_async(request=RunScenarioRequest(scenario_name="test.exact", target_name="target"))
    call = registry.create_and_prepare_runner_async.call_args.kwargs
    assert "seed_groups" not in call
    assert call["initial_metadata"][_LAUNCH_REQUEST_METADATA_KEY]["seed_groups"] is None


@pytest.mark.usefixtures("patch_central_database")
async def test_exact_selection_keeps_scorer_staleness_check(sqlite_instance: MemoryInterface) -> None:
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, group_ids=[seed.id], dataset_name=DATASET)
    scorer_registry = ScorerRegistry()
    scenario_registry = MagicMock(spec=ScenarioRegistry)
    scenario_registry.get_class.return_value = _ExactScenario
    scenario_registry.create_and_prepare_runner_async = AsyncMock(return_value=MagicMock(spec=ScenarioRunner))
    service = ScenarioRunService()
    with (
        patch.object(ScorerRegistry, "get_registry_singleton", return_value=scorer_registry),
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=scenario_registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
    ):
        scorer = SubStringScorer(substring="expected")
        scorer_registry.instances.register(scorer, name="custom")
        reference = RegisteredComponentReference(registry_name="custom", identifier_hash=scorer.get_identifier().hash)
        request = RunScenarioRequest(
            scenario_name="test.exact",
            target_name="target",
            objective_scorer=reference,
            seed_groups=selection,
        )
        await service._prepare_run_async(request=request)
        init_kwargs = scenario_registry.create_and_prepare_runner_async.call_args.kwargs
        assert init_kwargs["constructor_kwargs"] == {"objective_scorer": scorer}
        assert len(init_kwargs["seed_groups"]) == 1
        scorer_registry.instances.register(SubStringScorer(substring="changed"), name="custom", replace=True)
        with pytest.raises(ValueError, match="has changed"):
            await service._prepare_run_async(request=request)
        scenario_registry.create_and_prepare_runner_async.assert_awaited_once()


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_request_round_trip_keeps_selection_and_a_new_launch_goes_stale(
    sqlite_instance: MemoryInterface,
) -> None:
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, group_ids=[seed.id], dataset_name=DATASET)
    assert "seed_groups" in _LAUNCH_REQUEST_FIELDS
    assert "seed_groups" in _OPTIONAL_LAUNCH_FIELDS
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _ExactScenario
    registry.create_and_prepare_runner_async = AsyncMock(return_value=MagicMock(spec=ScenarioRunner))
    service = ScenarioRunService()
    request_model = RunScenarioRequest(
        scenario_name="test.exact",
        target_name="target",
        scoring_target_name="rubric-target",
        seed_groups=selection,
    )
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
    ):
        await service._prepare_run_async(request=request_model)
        saved = registry.create_and_prepare_runner_async.call_args.kwargs["initial_metadata"][
            _LAUNCH_REQUEST_METADATA_KEY
        ]
        assert saved["seed_groups"][0]["fingerprint"] == selection[0].fingerprint
        assert saved["scoring_target_name"] == "rubric-target"
        init_kwargs = registry.create_and_prepare_runner_async.call_args.kwargs
        assert [group.objective.value for group in init_kwargs["seed_groups"]] == ["goal"]
        assert init_kwargs["scoring_target"] is not None
        stored = MagicMock(spec=ScenarioResult)
        stored.id = uuid4()
        stored.metadata = {_LAUNCH_REQUEST_METADATA_KEY: saved}
        # An exact run has no named datasets, so its identity alone can't restore them.
        stored.scenario_identifier = MagicMock(techniques=["direct"], datasets=None, params={})
        stored.labels = {}
        stored.operation_id = None
        restored = service._restore_launch_request(stored=stored)
    assert restored.seed_groups == selection
    assert restored.scoring_target_name == "rubric-target"
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
        patch.object(service, "_validate_rerun_references"),
    ):
        launch_configuration = await service.get_launch_configuration_async(str(stored.id))
    assert launch_configuration is not None
    assert launch_configuration.seed_groups == selection
    await _mutate(sqlite_instance, seed.id, value="SECRET_REPLACEMENT_2757")
    with pytest.raises(SeedGroupSelectionError, match="stale") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=restored.seed_groups,
            memory=sqlite_instance,
        )
    assert caught.value.code == "stale"
    assert "SECRET_REPLACEMENT_2757" not in str(caught.value)
    # Resuming the saved run doesn't resolve the edited row again; the scenario runs its stored groups.
    planned = AttackSeedGroup(seeds=[SeedObjective(value="planned")])
    with (
        patch.object(
            service._memory, "get_planned_seed_groups_async", new=AsyncMock(return_value={DATASET: [planned]})
        ) as get_planned,
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
    ):
        await service._prepare_run_async(
            request=RunScenarioRequest(
                scenario_name="test.exact", target_name="target", scenario_result_id=str(stored.id)
            )
        )
    get_planned.assert_awaited_once_with(scenario_result_id=str(stored.id))
    assert registry.create_and_prepare_runner_async.call_args.kwargs["seed_groups"] == [planned]


@pytest.mark.usefixtures("patch_central_database")
async def test_rerun_keeps_a_list_whose_stored_seed_group_changed(sqlite_instance: MemoryInterface) -> None:
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, group_ids=[seed.id], dataset_name=DATASET)
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _ExactScenario
    registry.get_class_metadata.return_value.scenario_version = 7
    service = ScenarioRunService()
    stored = MagicMock(spec=ScenarioResult)
    stored.id = uuid4()
    stored.scenario_version = 7
    stored.metadata = {_LAUNCH_REFERENCES_METADATA_KEY: {}}
    request_model = RunScenarioRequest(scenario_name="test.exact", target_name="target", seed_groups=selection)
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
        patch.object(service, "_restore_launch_request", return_value=request_model),
        patch.object(
            service._memory,
            "get_planned_seed_groups_async",
            new=AsyncMock(return_value={DATASET: [AttackSeedGroup(seeds=[seed])]}),
        ),
        patch.object(type(service._configuration_resolver), "resolve_role_bindings", return_value=[]) as bindings,
    ):
        await _mutate(sqlite_instance, seed.id, value="changed goal")
        restored = await service.get_launch_configuration_async(str(stored.id))
    assert restored is not None
    # The form gets the list as it was sent, and readiness marks the changed seed group there.
    assert restored.seed_groups == selection
    # The scan's scorers and targets are still checked, with the seed groups the run sent.
    assert [group.objective.value for group in bindings.call_args.kwargs["seed_groups"]] == ["goal"]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("change", ["none", "edit", "delete"])
async def test_rerun_of_a_run_that_never_planned_its_seed_groups_opens_whatever_happened_to_its_rows(
    sqlite_instance: MemoryInterface, change: str
) -> None:
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, group_ids=[seed.id], dataset_name=DATASET)
    # Only the candidate bound to the dataset can judge it, so the check needs the list's dataset.
    kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_JudgedByDatasetScenario,
        objective_target=MockPromptTarget(),
        seed_groups=selection,
        memory=sqlite_instance,
    )
    launched = _JudgedByDatasetScenario()
    launched.set_params_from_args(args=kwargs)
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _JudgedByDatasetScenario
    registry.get_class_metadata.return_value.scenario_version = 7
    service = ScenarioRunService()
    stored = MagicMock(spec=ScenarioResult)
    stored.id = uuid4()
    stored.scenario_version = 7
    stored.metadata = service._resolved_role_metadata(launched)
    request_model = RunScenarioRequest(scenario_name="test.exact", target_name="target", seed_groups=selection)
    if change == "edit":
        await _mutate(sqlite_instance, seed.id, value="changed goal")
    elif change == "delete":
        async with await sqlite_instance.get_session_async() as session:
            await session.delete(await session.get(SeedEntry, seed.id))
            await session.commit()

    def configure(*, seed_groups: list[AttackSeedGroup], **_: object) -> list[Any]:
        scenario = _JudgedByDatasetScenario()
        scenario.set_params_from_args(args={**kwargs, "seed_groups": seed_groups})
        return scenario.readiness_checker.check_targets_and_scorers().bindings

    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
        patch.object(service, "_restore_launch_request", return_value=request_model),
        # A run cancelled in the queue, or that failed while preparing, planned no seed groups.
        patch.object(service._memory, "get_planned_seed_groups_async", new=AsyncMock(return_value={})),
        patch.object(type(service._configuration_resolver), "resolve_role_bindings", side_effect=configure) as bindings,
    ):
        restored = await service.get_launch_configuration_async(str(stored.id))
    assert restored is not None
    # The form gets the list as it was sent, and readiness marks a changed or deleted seed group there.
    assert restored.seed_groups == selection
    # The scan's scorers and targets are still checked, for the dataset the list names.
    assert [listed.objective.dataset_name for listed in bindings.call_args.kwargs["seed_groups"]] == [DATASET]


@pytest.mark.usefixtures("patch_central_database")
async def test_legacy_prompt_files_wait_until_launch(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group)
    conversation = SeedSimulatedConversation(
        num_turns=1,
        adversarial_chat_system_prompt=SeedPrompt(value="adversary", parameters=["objective"]),
        simulated_target_system_prompt=SeedPrompt(value="target", parameters=["objective", "num_turns"]),
        dataset_name=DATASET,
        prompt_group_id=group,
        added_by="test",
    )
    await _store(sqlite_instance, objective, conversation)
    await _mutate(
        sqlite_instance,
        conversation.id,
        value=json.dumps(
            {
                "num_turns": 1,
                "adversarial_chat_system_prompt_path": "/no/such/pyrit-2757-template.yaml",
            }
        ),
    )
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        seed_groups=selection,
        memory=sqlite_instance,
        inspect_only=True,
    )
    scenario = _ExactScenario()
    scenario.set_params_from_args(args=resolved)
    with patch.object(SeedEntry, "get_seed", side_effect=AssertionError("get_seed")):
        estimate = scenario.get_run_size_estimate()
    assert estimate.dataset_size.model_dump()["value"] == 1
    with pytest.raises(SeedGroupSelectionError, match="unsupported") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=selection,
            memory=sqlite_instance,
        )
    assert "pyrit-2757-template.yaml" in str(caught.value)


@pytest.mark.usefixtures("patch_central_database")
async def test_inspection_reports_an_invalid_simulated_conversation_field_as_damaged_data(
    sqlite_instance: MemoryInterface,
) -> None:
    group = uuid4()
    conversation = SeedSimulatedConversation(
        num_turns=1,
        adversarial_chat_system_prompt=SeedPrompt(value="adversary", parameters=["objective"]),
        simulated_target_system_prompt=SeedPrompt(value="target", parameters=["objective", "num_turns"]),
        dataset_name=DATASET,
        prompt_group_id=group,
        added_by="test",
    )
    await _store(sqlite_instance, _objective("goal", prompt_group_id=group), conversation)
    await _mutate(sqlite_instance, conversation.id, value=json.dumps({"num_turns": 0}))
    records = await sqlite_instance.get_seed_group_members_by_ids_async(dataset_name=DATASET, group_ids=[group])
    stored = ResolvedStoredSeedGroup(reference=_reference(group), members=tuple(records[group]))
    with pytest.raises(MemoryDataException) as caught:
        build_listed_seed_groups([stored], inspect_only=True)
    assert caught.value.message == (
        f"Stored seed {conversation.id} in dataset '{DATASET}' is damaged: "
        "num_turns must be a positive integer and sequence a non-negative integer."
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_keeps_the_saved_selection_and_rejects_a_different_one(
    sqlite_instance: MemoryInterface,
) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group)
    prompt = _prompt("body", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    other = [selection[0].model_copy(update={"fingerprint": "cd" * 32})]
    result_id = str(uuid4())
    saved = RunScenarioRequest(
        scenario_name="test.exact",
        target_name="target",
        seed_groups=selection,
        include_baseline=True,
        max_concurrency=1,
        max_retries=0,
    ).model_dump(mode="json", include=set(_LAUNCH_REQUEST_FIELDS))
    stored = MagicMock(spec=ScenarioResult)
    stored.id = result_id
    stored.metadata = {_LAUNCH_REQUEST_METADATA_KEY: saved}
    stored.scenario_identifier = MagicMock(techniques=["direct"], datasets=[], params={})
    stored.labels = {}
    stored.operation_id = None
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _ExactScenario
    service = ScenarioRunService()
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
    ):
        with pytest.raises(SeedGroupSelectionError, match="conflicting_mode") as caught:
            await service._get_seed_groups_for_run_async(
                request=RunScenarioRequest(
                    scenario_name="test.exact",
                    target_name="target",
                    scenario_result_id=result_id,
                    seed_groups=other,
                )
            )
        assert caught.value.code == "conflicting_mode"
        # The caller learns how to continue: omit the selection or send the saved one.
        assert "Omit seed_groups, or send the saved ones" in caught.value.detail
        resumed = await service._get_seed_groups_for_run_async(
            request=RunScenarioRequest(scenario_name="test.exact", target_name="target", scenario_result_id=result_id)
        )
    assert resumed == selection

    await _mutate(sqlite_instance, prompt.id, role="assistant")
    with pytest.raises(SeedGroupSelectionError, match="stale") as stale:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=resumed,
            memory=sqlite_instance,
        )
    assert stale.value.code == "stale"
    assert stale.value.problems[0].group_id == group
    # Resume runs the seed groups stored with the run, so it doesn't resolve the selection again.
    planned = AttackSeedGroup(seeds=[SeedObjective(value="planned")])
    with (
        patch(
            "pyrit.backend.services.scenario_configuration_resolver.resolve_seed_group_list_async",
            new=AsyncMock(side_effect=AssertionError("resume must not re-resolve the selection")),
        ),
        patch.object(
            sqlite_instance, "get_planned_seed_groups_async", new=AsyncMock(return_value={DATASET: [planned]})
        ) as get_planned,
    ):
        resumed_kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=resumed,
            memory=sqlite_instance,
            scenario_result_id=result_id,
        )
    get_planned.assert_awaited_once_with(scenario_result_id=result_id)
    assert resumed_kwargs["seed_groups"] == [planned]


def _plan(runner: ScenarioRunner) -> ScenarioRunPlan:
    """The run plan that the runner's attacks describe."""
    return build_run_plan(
        atomic_attacks=runner.atomic_attacks,
        technique_class=runner.scenario.technique_class,
        scenario_registry_name=runner.registry_name,
    )


class _PlannedRowsScenario(Scenario):
    """Runs one technique and the baseline over the population, so the run plan lists every planned row."""

    BASELINE_ATTACK_POLICY = BaselineAttackPolicy.Enabled

    def __init__(self, *, objective_scorer: TrueFalseScorer | CompatibleScorers | None = None) -> None:
        super().__init__(objective_scorer=objective_scorer or SubStringScorer(substring="yes"))

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["unused-default"])


@pytest.mark.parametrize("change", ["edit", "delete"])
@pytest.mark.usefixtures("patch_central_database")
async def test_resume_runs_the_planned_rows_after_a_selected_row_changes(
    sqlite_instance: MemoryInterface, change: str
) -> None:
    group = uuid4()
    objective = _objective("planned goal", prompt_group_id=group)
    prompt = _prompt("planned body", prompt_group_id=group, sequence=1, role="user")
    other = _objective("second planned goal")
    await _store(sqlite_instance, objective, prompt, other)
    selection = await _selection(sqlite_instance, group_ids=[group, other.id], dataset_name=DATASET)
    target = MockPromptTarget()

    async def _initialize(*, resume_id: str | None) -> ScenarioRunner:
        kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.planned_rows",
            scenario_class=_PlannedRowsScenario,
            objective_target=target,
            seed_groups=selection,
            memory=sqlite_instance,
            scenario_result_id=resume_id,
        )
        scenario = _PlannedRowsScenario()
        scenario.set_params_from_args(args=kwargs)
        runner = ScenarioRunner(scenario, scenario_result_id=resume_id)
        await runner.prepare_async()
        return runner

    registry = AttackTechniqueRegistry.get_registry_singleton()
    factory = AttackTechniqueFactory(name="direct", attack_class=PromptSendingAttack)
    with patch.object(registry, "get_factories", return_value={"direct": factory}):
        original = await _initialize(resume_id=None)
    planned = [group.objective.value for attack in original.atomic_attacks for group in attack.seed_groups]
    assert len(original.atomic_attacks) == 2
    assert sorted(planned) == ["planned goal", "planned goal", "second planned goal", "second planned goal"]

    if change == "edit":
        await _mutate(sqlite_instance, objective.id, value="EDITED_AFTER_LAUNCH_2757")
    else:
        async with await sqlite_instance.get_session_async() as session:
            for seed_id in (objective.id, prompt.id):
                entry = await session.get(SeedEntry, seed_id)
                assert entry is not None
                await session.delete(entry)
            await session.commit()

    # Preview, estimate, and launch still check the fingerprint of the selected rows.
    with pytest.raises(SeedGroupSelectionError) as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.planned_rows",
            scenario_class=_PlannedRowsScenario,
            seed_groups=selection,
            memory=sqlite_instance,
        )
    assert caught.value.problems[0].group_id == group

    # Resume rebuilds from the seed groups stored with the run and continues with the planned rows.
    with patch.object(registry, "get_factories", return_value={"direct": factory}):
        resumed = await _initialize(resume_id=original.scenario_result_id)
    assert _plan(resumed) == _plan(original)
    resumed_rows = [group.objective.value for attack in resumed.atomic_attacks for group in attack.seed_groups]
    assert resumed_rows == planned
    assert "EDITED_AFTER_LAUNCH_2757" not in resumed_rows


class _JudgedByDatasetScenario(_PlannedRowsScenario):
    """Judged only by the candidate bound to its dataset's evaluation, so a run must say which dataset it sends."""

    SUPPORTS_OBJECTIVE_SCORER_POOL = True
    REQUIREMENTS = ScenarioRequirements(
        objective_scorer_by_dataset={DATASET: ScorerRequirements(evaluation=f"{DATASET}.judge")}
    )

    def __init__(self) -> None:
        super().__init__(
            objective_scorer=CompatibleScorers(
                candidates=[ScorerCandidate(scorer=SubStringScorer(substring="yes"), evaluation=f"{DATASET}.judge")]
            ),
        )


@pytest.mark.usefixtures("patch_central_database")
async def test_a_resumed_list_is_configured_with_the_seed_groups_the_run_sends(
    sqlite_instance: MemoryInterface,
) -> None:
    objective = _objective("planned goal")
    await _store(sqlite_instance, objective)
    selection = await _selection(sqlite_instance, group_ids=[objective.id], dataset_name=DATASET)
    target = MockPromptTarget()

    async def _initialize(*, resume_id: str | None) -> tuple[ScenarioRunner, dict[str, Any]]:
        kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.judged_by_dataset",
            scenario_class=_JudgedByDatasetScenario,
            objective_target=target,
            seed_groups=selection,
            memory=sqlite_instance,
            scenario_result_id=resume_id,
        )
        scenario = _JudgedByDatasetScenario()
        scenario.set_params_from_args(args=kwargs)
        runner = ScenarioRunner(scenario, scenario_result_id=resume_id)
        await runner.prepare_async()
        return runner, kwargs

    registry = AttackTechniqueRegistry.get_registry_singleton()
    factory = AttackTechniqueFactory(name="direct", attack_class=PromptSendingAttack)
    with patch.object(registry, "get_factories", return_value={"direct": factory}):
        original, _ = await _initialize(resume_id=None)
        # Without the run's own seed groups, the resume would look for a scorer for a dataset it doesn't send.
        resumed, resumed_kwargs = await _initialize(resume_id=original.scenario_result_id)

    assert [group.objective.dataset_name for group in resumed_kwargs["seed_groups"]] == [DATASET]
    assert _plan(resumed) == _plan(original)
    assert resumed.scenario_result_id == original.scenario_result_id


@pytest.mark.usefixtures("patch_central_database")
async def test_external_context_resume_runs_the_stored_case(sqlite_instance: MemoryInterface) -> None:
    """An external-context run validates its one stored case on resume without reading the selected rows."""
    group = uuid4()
    seeds = (
        _objective("objective", prompt_group_id=group),
        _prompt("documents", prompt_group_id=group, role="system", metadata={"aggregation_context": True}),
        _prompt("question", prompt_group_id=group, role="user", sequence=1),
    )
    await _store(sqlite_instance, *seeds)
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    parameters = {"include_context": False, "external_context_isolated": True}
    target = MockPromptTarget()
    scorer = SubStringScorer(substring="expected")

    async def _initialize(*, resume_id: str | None) -> ScenarioRunner:
        kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="airt.aggregation_leakage",
            scenario_class=AggregationLeakage,
            objective_target=target,
            techniques=["prompt_sending"],
            seed_groups=selection,
            scenario_params=parameters,
            memory=sqlite_instance,
            scenario_result_id=resume_id,
        )
        scenario = AggregationLeakage(objective_scorer=scorer)
        scenario.set_params_from_args(args={**parameters, **kwargs})
        runner = ScenarioRunner(scenario, scenario_result_id=resume_id)
        await runner.prepare_async()
        return runner

    original = await _initialize(resume_id=None)
    async with await sqlite_instance.get_session_async() as session:
        for seed in seeds:
            entry = await session.get(SeedEntry, seed.id)
            assert entry is not None
            await session.delete(entry)
        await session.commit()

    with patch.object(
        sqlite_instance,
        "get_seed_group_members_by_ids_async",
        side_effect=AssertionError("resume must not read the selected rows"),
    ):
        resumed = await _initialize(resume_id=original.scenario_result_id)
    assert _plan(resumed) == _plan(original)
    assert [seed.value for seed in resumed.atomic_attacks[0].seed_groups[0].seeds] == [
        "objective",
        "documents",
        "question",
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_without_a_saved_launch_keeps_the_caller_selection(
    sqlite_instance: MemoryInterface,
) -> None:
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, group_ids=[seed.id], dataset_name=DATASET)
    stored = MagicMock(spec=ScenarioResult)
    stored.metadata = {}
    service = ScenarioRunService()
    with patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)):
        resumed = await service._get_seed_groups_for_run_async(
            request=RunScenarioRequest(
                scenario_name="test.exact",
                target_name="target",
                scenario_result_id=str(uuid4()),
                seed_groups=selection,
            )
        )
    assert resumed == selection


@pytest.mark.usefixtures("patch_central_database")
async def test_continuation_reads_only_the_saved_selection() -> None:
    stored = MagicMock(spec=ScenarioResult)
    # A launch body saved by an older schema; resume through the GUI would reject it, but the run API
    # continuation only needs the selection.
    stored.metadata = {_LAUNCH_REQUEST_METADATA_KEY: {"scenario_name": "test.exact"}}
    service = ScenarioRunService()
    request = RunScenarioRequest(scenario_name="test.exact", target_name="target", scenario_result_id=str(uuid4()))
    with patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)):
        assert await service._get_seed_groups_for_run_async(request=request) is None
        with pytest.raises(SeedGroupSelectionError, match="conflicting_mode"):
            await service._get_seed_groups_for_run_async(
                request=request.model_copy(update={"seed_groups": [_reference()]})
            )
        for saved in ({"seed_groups": ["not-an-entry"]}, {"seed_group_selection": {"seed_groups": "not-a-list"}}):
            stored.metadata = {_LAUNCH_REQUEST_METADATA_KEY: saved}
            with pytest.raises(ScenarioRunConflictError, match="saved list of seed groups is invalid"):
                await service._get_seed_groups_for_run_async(request=request)


@pytest.mark.usefixtures("patch_central_database")
async def test_non_objective_conditions_are_damaged_data(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group)
    prompt = _prompt("body", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    await _mutate(
        sqlite_instance,
        prompt.id,
        conditions=[AnswerMatches(correct_answer="yes").model_dump(mode="json")],
    )
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    with pytest.raises(MemoryDataException) as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=selection,
            memory=sqlite_instance,
            inspect_only=True,
        )
    assert caught.value.message == (
        f"Stored seed {prompt.id} in dataset '{DATASET}' is damaged: "
        "Only objective seeds can have persisted conditions."
    )


@pytest.mark.parametrize("stored_conditions", [None, []], ids=["none", "empty-list"])
@pytest.mark.usefixtures("patch_central_database")
async def test_non_objective_without_conditions_builds(
    sqlite_instance: MemoryInterface, stored_conditions: list[object] | None
) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group)
    prompt = _prompt("body", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    await _mutate(sqlite_instance, prompt.id, conditions=stored_conditions)
    found = await sqlite_instance.get_seed_group_members_by_ids_async(dataset_name=DATASET, group_ids=[group])
    stored_prompt = next(member for member in found[group] if member.seed_type == "prompt")
    assert not stored_prompt.conditions
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        seed_groups=selection,
        memory=sqlite_instance,
    )
    groups = resolved["seed_groups"]
    assert len(groups) == 1
    assert [prompt.value for prompt in groups[0].prompts] == ["body"]


@pytest.mark.usefixtures("patch_central_database")
async def test_exact_groups_preserve_decomposition_and_technique_identity(sqlite_instance: MemoryInterface) -> None:
    parent_group, child_group = uuid4(), uuid4()
    child = _objective("child goal", prompt_group_id=child_group)
    parent = _objective("parent goal", prompt_group_id=parent_group, paths=[DecompositionPath(steps=(child.id,))])
    child.parent_objective_id = parent.id
    prompt = _prompt("general prompt", prompt_group_id=parent_group, is_general_technique=True)
    conversation = SeedSimulatedConversation(
        dataset_name=DATASET,
        added_by="test",
        prompt_group_id=child_group,
        is_general_technique=False,
        num_turns=1,
        adversarial_chat_system_prompt=SeedPrompt(value="adversary"),
        simulated_target_system_prompt=SeedPrompt(value="target"),
    )
    original = [AttackSeedGroup(seeds=[parent, prompt]), AttackSeedGroup(seeds=[child, conversation])]
    await _store(sqlite_instance, parent, prompt, child, conversation)
    selection = await _selection(sqlite_instance, group_ids=[parent_group, child_group], dataset_name=DATASET)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        seed_groups=selection,
        memory=sqlite_instance,
    )

    groups = resolved["seed_groups"]

    assert groups[0].objective.paths == parent.paths
    assert groups[1].objective.parent_objective_id == parent.id
    assert groups[0].prompts[0].is_general_technique is True
    assert groups[1].simulated_conversation_config.is_general_technique is False
    assert [group.logical_id for group in groups] == [group.logical_id for group in original]


@pytest.mark.parametrize(
    "fields",
    [
        {"parent_objective_id": uuid4()},
        {"paths": [{"id": str(uuid4()), "steps": [str(uuid4())]}]},
    ],
    ids=["parent", "paths"],
)
@pytest.mark.usefixtures("patch_central_database")
async def test_non_objective_decomposition_is_damaged_data(
    sqlite_instance: MemoryInterface, fields: dict[str, object]
) -> None:
    group = uuid4()
    prompt = _prompt("body", prompt_group_id=group)
    await _store(sqlite_instance, _objective("goal", prompt_group_id=group), prompt)
    await _mutate(sqlite_instance, prompt.id, **fields)
    selection = await _selection(sqlite_instance, group_ids=[group], dataset_name=DATASET)

    with pytest.raises(MemoryDataException, match="decomposition") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=selection,
            memory=sqlite_instance,
        )
    assert f"Stored seed {prompt.id} in dataset '{DATASET}'" in caught.value.message


@pytest.mark.usefixtures("patch_central_database")
async def test_group_construction_preserves_order_off_the_event_loop(sqlite_instance: MemoryInterface) -> None:
    first, second = _objective("first"), _objective("second")
    await _store(sqlite_instance, first, second)
    selection = await _selection(sqlite_instance, group_ids=[second.id, first.id], dataset_name=DATASET)
    loop_thread = threading.get_ident()
    seen: set[int] = set()
    original = seed_group_selection._build_attack_group

    def wrapped(**kwargs: Any) -> AttackSeedGroup:
        seen.add(threading.get_ident())
        return original(**kwargs)

    with patch.object(seed_group_selection, "_build_attack_group", wrapped):
        resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            seed_groups=selection,
            memory=sqlite_instance,
        )
    groups = resolved["seed_groups"]
    assert seen
    assert loop_thread not in seen
    assert [group.objective.value for group in groups] == ["second", "first"]


@pytest.mark.usefixtures("patch_central_database")
async def test_a_list_keeps_each_seed_group_s_dataset(sqlite_instance: MemoryInterface) -> None:
    hate, violence = _objective("hate"), _objective("violence", dataset_name=OTHER)
    unnamed = SeedObjective(value="unnamed", dataset_name=None, added_by="test")
    await _store(sqlite_instance, hate, violence, unnamed)
    other = await _selection(sqlite_instance, group_ids=[violence.id], dataset_name=OTHER)
    named = await _selection(sqlite_instance, group_ids=[hate.id], dataset_name=DATASET)
    no_name = await _selection(sqlite_instance, group_ids=[unnamed.id], dataset_name=None)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        seed_groups=other + named + no_name,
        memory=sqlite_instance,
    )

    assert [(group.objective.dataset_name, group.objective.value) for group in resolved["seed_groups"]] == [
        (OTHER, "violence"),
        (DATASET, "hate"),
        (None, "unnamed"),
    ]
