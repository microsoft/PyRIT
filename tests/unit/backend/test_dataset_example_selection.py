# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Exact dataset example selection: fingerprint, resolver, estimate, and launch persistence."""

import json
import threading
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from pyrit.backend.services import ScenarioRunService
from pyrit.backend.services.dataset_example_fingerprint import dataset_example_fingerprint
from pyrit.backend.services.dataset_example_selection import resolve_dataset_example_selection_async
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.backend.services.scenario_run_service import (
    _LAUNCH_REFERENCES_METADATA_KEY,
    _LAUNCH_REQUEST_FIELDS,
    _LAUNCH_REQUEST_METADATA_KEY,
    _OPTIONAL_LAUNCH_FIELDS,
    ScenarioRunConflictError,
)
from pyrit.datasets import SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.models import (
    AnswerMatches,
    AttackSeedGroup,
    DatasetExampleReference,
    DatasetExampleSelection,
    DatasetExampleSelectionError,
    DatasetFetchPolicy,
    DatasetSourceInput,
    DecompositionPath,
    ScenarioDatasetRequest,
    ScenarioResult,
    ScenarioRunSizeEstimateRequest,
    Seed,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.models.scenario_readiness import ScenarioReadiness
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    DatasetAttackConfiguration,
    ExactExampleDatasetConfiguration,
    Scenario,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.scenarios.airt import AggregationLeakage, Decomposition, Psychosocial
from pyrit.scenario.scenarios.foundry import AssertPolicy
from pyrit.scenario.scenarios.garak import (
    ApiKey,
    AudioAchillesHeel,
    Divergence,
    Encoding,
    Exploitation,
    Glitch,
    LatentInjection,
    LeakReplay,
    MalwareGen,
    PackageHallucination,
    PromptInject,
    ProPILE,
    SystemPromptExtraction,
    WebInjection,
)
from pyrit.scenario.scenarios.technique import Execute
from pyrit.score import SubStringScorer, TrueFalseScorer
from unit.mocks import MockPromptTarget

DATASET = "exact-selection"
OTHER = "exact-other"
NAMED = f"dataset:named:{DATASET}"
OTHER_KEY = f"dataset:named:{OTHER}"
UNNAMED = "dataset:unnamed"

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
            version=1,
            technique_class=_Technique,
            objective_scorer=objective_scorer or SubStringScorer(substring="yes"),
            default_dataset_config=DatasetAttackConfiguration(dataset_names=["unused-default"]),
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return []


class _NoDatasetScenario(Scenario):
    @classmethod
    def supported_parameters(cls):
        return [parameter for parameter in super().supported_parameters() if parameter.name != "dataset_config"]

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
    memory: MemoryInterface, *, selection_key: str, example_ids: Sequence[UUID], dataset_name: str | None
) -> DatasetExampleSelection:
    found = await memory.get_seed_examples_by_ids_async(dataset_name=dataset_name, example_ids=example_ids)
    return DatasetExampleSelection(
        examples=[
            DatasetExampleReference(
                selection_key=selection_key,
                example_id=example_id,
                fingerprint=dataset_example_fingerprint(
                    selection_key=selection_key, example_id=example_id, members=found[example_id]
                ),
            )
            for example_id in example_ids
        ]
    )


def _reference(example_id: UUID | None = None, *, selection_key: str = NAMED) -> DatasetExampleReference:
    return DatasetExampleReference(selection_key=selection_key, example_id=example_id or uuid4(), fingerprint="ab" * 32)


@pytest.mark.usefixtures("patch_central_database")
async def test_batch_read_matches_single_example_reads(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    seeds = [
        _objective("goal", prompt_group_id=group),
        _prompt("first", prompt_group_id=group, sequence=0, role="user"),
        _prompt("second", prompt_group_id=group, sequence=1, role="assistant"),
        _objective("alone"),
    ]
    await _store(sqlite_instance, *seeds)
    example_ids = [group, seeds[3].id]
    batched = await sqlite_instance.get_seed_examples_by_ids_async(dataset_name=DATASET, example_ids=example_ids)
    singles = [
        await sqlite_instance.get_seed_example_async(dataset_name=DATASET, example_id=example_id)
        for example_id in example_ids
    ]
    assert [batched[example_id] for example_id in example_ids] == singles
    assert [member.seed_type for member in batched[group]] == ["objective", "prompt", "prompt"]
    assert [member.value for member in batched[group]] == ["goal", "first", "second"]


@pytest.mark.usefixtures("patch_central_database")
async def test_resolver_keeps_request_order_members_and_provenance(sqlite_instance: MemoryInterface) -> None:
    examples = []
    for index in range(6):
        group = uuid4()
        examples.append(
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
    await _store(sqlite_instance, *[seed for example in examples for seed in example[1:]])
    requested = list(reversed([example[0] for example in examples]))
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=requested, dataset_name=DATASET)

    resolved = await resolve_dataset_example_selection_async(selection=selection, memory=sqlite_instance)

    assert [item.reference.example_id for item in resolved] == requested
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
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[prompt.id], dataset_name=DATASET)
    before = await _count_seeds(sqlite_instance)
    await _mutate(sqlite_instance, prompt.id, **{field: value})
    original_fingerprint = selection.examples[0].fingerprint
    reread = await sqlite_instance.get_seed_example_async(dataset_name=DATASET, example_id=prompt.id)
    assert (
        dataset_example_fingerprint(selection_key=NAMED, example_id=prompt.id, members=reread) != original_fingerprint
    )

    with pytest.raises(DatasetExampleSelectionError, match="stale") as caught:
        await resolve_dataset_example_selection_async(selection=selection, memory=sqlite_instance)

    assert caught.value.code == "stale"
    assert caught.value.example_id == prompt.id
    assert "SECRET_SEED_TEXT_2757" not in str(caught.value)
    assert await _count_seeds(sqlite_instance) == before
    stored = await sqlite_instance.get_seed_example_async(dataset_name=DATASET, example_id=prompt.id)
    changed = next(member for member in stored if member.id == prompt.id)
    assert getattr(changed, field) == value


@pytest.mark.usefixtures("patch_central_database")
async def test_membership_and_condition_changes_are_stale(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group, conditions=[AnswerMatches(correct_answer="yes")])
    prompt = _prompt("body", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)

    extra = _prompt("added", prompt_group_id=group, sequence=2, role="user")
    await _store(sqlite_instance, extra)
    with pytest.raises(DatasetExampleSelectionError, match="stale"):
        await resolve_dataset_example_selection_async(selection=selection, memory=sqlite_instance)

    await _mutate(sqlite_instance, extra.id, prompt_group_id=None, dataset_name="somewhere-else")
    current = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    await _mutate(
        sqlite_instance,
        objective.id,
        conditions=[AnswerMatches(correct_answer="no").model_dump(mode="json")],
    )
    with pytest.raises(DatasetExampleSelectionError, match="stale"):
        await resolve_dataset_example_selection_async(selection=current, memory=sqlite_instance)

    refreshed = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    async with await sqlite_instance.get_session_async() as session:
        entry = await session.get(SeedEntry, prompt.id)
        assert entry is not None
        await session.delete(entry)
        await session.commit()
    with pytest.raises(DatasetExampleSelectionError, match="stale"):
        await resolve_dataset_example_selection_async(selection=refreshed, memory=sqlite_instance)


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
    alpha = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    beta = await _selection(sqlite_instance, selection_key=OTHER_KEY, example_ids=[group], dataset_name=OTHER)

    resolved_alpha = await resolve_dataset_example_selection_async(selection=alpha, memory=sqlite_instance)
    resolved_beta = await resolve_dataset_example_selection_async(selection=beta, memory=sqlite_instance)

    assert {member.value for member in resolved_alpha[0].members} == {"alpha", "alpha prompt"}
    assert {member.value for member in resolved_beta[0].members} == {"beta", "beta prompt"}
    assert alpha.examples[0].fingerprint != beta.examples[0].fingerprint
    combined = DatasetExampleSelection(examples=[alpha.examples[0], beta.examples[0]])
    both = await resolve_dataset_example_selection_async(selection=combined, memory=sqlite_instance)
    assert [item.reference.selection_key for item in both] == [NAMED, OTHER_KEY]


@pytest.mark.usefixtures("patch_central_database")
async def test_duplicate_missing_and_invalid_key(sqlite_instance: MemoryInterface) -> None:
    seed = _objective("only")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[seed.id], dataset_name=DATASET)
    duplicate = DatasetExampleSelection(examples=[selection.examples[0], selection.examples[0]])
    with pytest.raises(DatasetExampleSelectionError, match="duplicate") as duplicate_error:
        await resolve_dataset_example_selection_async(selection=duplicate, memory=sqlite_instance)
    assert duplicate_error.value.code == "duplicate"

    missing = DatasetExampleSelection(examples=[_reference()])
    with pytest.raises(DatasetExampleSelectionError, match="missing") as missing_error:
        await resolve_dataset_example_selection_async(selection=missing, memory=sqlite_instance)
    assert missing_error.value.code == "missing"

    for key in ("nope", "dataset:named:", "dataset:other"):
        invalid = DatasetExampleSelection(examples=[_reference(selection_key=key)])
        with pytest.raises(DatasetExampleSelectionError, match="invalid_key") as invalid_error:
            await resolve_dataset_example_selection_async(selection=invalid, memory=sqlite_instance)
        assert invalid_error.value.code == "invalid_key"


@pytest.mark.usefixtures("patch_central_database")
async def test_unnamed_selection_does_not_include_named_rows(sqlite_instance: MemoryInterface) -> None:
    named = _objective("named")
    unnamed = SeedObjective(value="unnamed", dataset_name=None, added_by="test")
    await _store(sqlite_instance, named, unnamed)
    selection = await _selection(sqlite_instance, selection_key=UNNAMED, example_ids=[unnamed.id], dataset_name=None)
    resolved = await resolve_dataset_example_selection_async(selection=selection, memory=sqlite_instance)
    assert [member.value for member in resolved[0].members] == ["unnamed"]


def test_more_than_max_items_is_rejected_by_the_model() -> None:
    examples = [_reference() for _ in range(101)]
    with pytest.raises(ValidationError):
        DatasetExampleSelection(examples=examples)
    with pytest.raises(ValidationError):
        DatasetExampleSelection(examples=[])
    with pytest.raises(ValidationError):
        DatasetExampleReference(selection_key=NAMED, example_id=uuid4(), fingerprint="AB" * 32)
    with pytest.raises(ValidationError):
        DatasetExampleReference(selection_key=NAMED, example_id=uuid4(), fingerprint="abc", extra="no")


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "datasets",
    [
        ScenarioDatasetRequest(sources=[DatasetSourceInput(name="harmbench")]),
        ScenarioDatasetRequest(filters={"harm_categories": ["violence"]}),
        ScenarioDatasetRequest(max_total=2),
        ScenarioDatasetRequest(max_per_dataset=2),
        ScenarioDatasetRequest(fetch="never"),
    ],
)
async def test_exact_selection_rejects_population_overrides(datasets: ScenarioDatasetRequest) -> None:
    selection = DatasetExampleSelection(examples=[_reference()])
    with pytest.raises(DatasetExampleSelectionError, match="conflicting_mode") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            datasets=datasets,
            example_selection=selection,
        )
    assert caught.value.code == "conflicting_mode"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "fields",
    [
        {"dataset_names": ["harmbench"]},
        {"max_dataset_size": 3},
        {"dataset_filters": {"data_types": ["text"]}},
    ],
)
async def test_exact_selection_rejects_deprecated_dataset_fields(fields: dict[str, object]) -> None:
    request = ScenarioRunSizeEstimateRequest(
        example_selection=DatasetExampleSelection(examples=[_reference()]), **fields
    )
    with pytest.raises(DatasetExampleSelectionError, match="conflicting_mode"):
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            datasets=request.dataset_request,
            example_selection=request.example_selection,
        )


@pytest.mark.usefixtures("patch_central_database")
async def test_load_route_rejects_exact_selection_before_memory(sqlite_instance: MemoryInterface) -> None:
    selection = DatasetExampleSelection(examples=[_reference()])
    with (
        patch.object(sqlite_instance, "get_seed_examples_by_ids_async", new_callable=AsyncMock) as read,
        pytest.raises(DatasetExampleSelectionError, match="conflicting_mode"),
    ):
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            example_selection=selection,
            memory=sqlite_instance,
            reject_exact_selection=True,
        )
    read.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "scenario_class",
    [
        ApiKey,
        AssertPolicy,
        AudioAchillesHeel,
        Decomposition,
        Divergence,
        Encoding,
        Execute,
        Exploitation,
        Glitch,
        LatentInjection,
        LeakReplay,
        MalwareGen,
        PackageHallucination,
        PromptInject,
        ProPILE,
        Psychosocial,
        SystemPromptExtraction,
        WebInjection,
    ],
)
async def test_unsupported_scenarios_reject_exact_selection_before_resolution(scenario_class: type[Scenario]) -> None:
    with (
        patch(
            "pyrit.backend.services.scenario_configuration_resolver.resolve_dataset_example_selection_async",
            new_callable=AsyncMock,
        ) as read,
        pytest.raises(DatasetExampleSelectionError, match="unsupported") as caught,
    ):
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=scenario_class,
            example_selection=DatasetExampleSelection(examples=[_reference()]),
        )
    assert caught.value.code == "unsupported"
    read.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_without_dataset_config_is_unsupported() -> None:
    with pytest.raises(DatasetExampleSelectionError, match="unsupported") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_NoDatasetScenario,
            example_selection=DatasetExampleSelection(examples=[_reference()]),
        )
    assert caught.value.code == "unsupported"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("objective_count", [0, 2])
async def test_objective_count_does_not_reject_the_selection(
    sqlite_instance: MemoryInterface, objective_count: int
) -> None:
    group = uuid4()
    seeds: list[Seed[Any]] = [_objective(f"goal {index}", prompt_group_id=group) for index in range(objective_count)]
    seeds.append(_prompt("body", prompt_group_id=group, sequence=1, role="user"))
    await _store(sqlite_instance, *seeds)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    resolved_config = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=selection,
        memory=sqlite_instance,
    )
    members = resolved_config["dataset_config"]._selected_examples[0][1]
    assert sum(member.seed_type == "objective" for member in members) == objective_count
    assert any(member.value == "body" for member in members)
    scenario = _ExactScenario()
    scenario.set_params_from_args(args=resolved_config)
    with patch.object(
        ExactExampleDatasetConfiguration,
        "get_attack_seed_groups_async",
        new_callable=AsyncMock,
        side_effect=AssertionError("groups"),
    ):
        estimate = await scenario.get_run_size_estimate_async()
    assert estimate.dataset_size.model_dump() == {"kind": "bounded", "value": 1}


async def test_exact_selection_keeps_the_explicit_scoring_target(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    await _store(sqlite_instance, _prompt("body", prompt_group_id=group, sequence=1, role="user"))
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    scoring_target = MockPromptTarget()
    with patch.object(ScenarioConfigurationResolver, "resolve_target", return_value=scoring_target) as resolve_target:
        resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            scoring_target_name="rubric-target",
            example_selection=selection,
            memory=sqlite_instance,
        )

    resolve_target.assert_called_once_with(target_name="rubric-target")
    assert resolved["scoring_target"] is scoring_target
    assert isinstance(resolved["dataset_config"], ExactExampleDatasetConfiguration)
    assert "dataset_overrides" not in resolved


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("objective_count", [0, 2])
async def test_launch_build_reports_unsupported_without_hiding_the_example(
    sqlite_instance: MemoryInterface, objective_count: int
) -> None:
    group = uuid4()
    secret = f"SECRET_PROMPT_{objective_count}_2757"
    seeds: list[Seed[Any]] = [_objective(f"goal {index}", prompt_group_id=group) for index in range(objective_count)]
    seeds.append(_prompt(secret, prompt_group_id=group, sequence=1, role="user"))
    await _store(sqlite_instance, *seeds)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    resolved_config = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=selection,
        memory=sqlite_instance,
    )
    scenario = _ExactScenario()
    scenario.set_params_from_args(args=resolved_config)
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.dataset_size.model_dump() == {"kind": "bounded", "value": 1}

    with pytest.raises(DatasetExampleSelectionError, match="unsupported") as caught:
        await scenario._dataset_config.get_attack_seed_groups_async()

    error = caught.value
    assert error.code == "unsupported"
    assert error.example_id == group
    assert error.selection_key == NAMED
    assert str(group) in str(error)
    assert "objective" in str(error)
    assert secret not in str(error)
    assert "input_value" not in str(error)


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_build_reports_unsupported_for_multiple_simulated_conversations(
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
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    resolved_config = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=selection,
        memory=sqlite_instance,
    )
    scenario = _ExactScenario()
    scenario.set_params_from_args(args=resolved_config)
    estimate = await scenario.get_run_size_estimate_async()
    stored_members = scenario._dataset_config._selected_examples[0][1]
    assert estimate.dataset_size.model_dump() == {"kind": "bounded", "value": 1}
    assert sum(member.seed_type == "simulated_conversation" for member in stored_members) == 2

    with pytest.raises(DatasetExampleSelectionError, match="unsupported") as caught:
        await scenario._dataset_config.get_attack_seed_groups_async()

    error = caught.value
    assert error.code == "unsupported"
    assert error.example_id == group
    assert "simulated conversation" in str(error)
    assert secret not in str(error)


@pytest.mark.usefixtures("patch_central_database")
async def test_text_prompt_is_supported_and_not_rendered(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group)
    prompt = _prompt("Hello {{name}}", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    resolved = await resolve_dataset_example_selection_async(selection=selection, memory=sqlite_instance)
    assert resolved[0].members[1].value == "Hello {{name}}"
    config = ExactExampleDatasetConfiguration(examples=[(resolved[0].reference, resolved[0].members)])
    groups = await config.get_attack_seed_groups_async(apply_sampling=True)
    assert len(groups) == 1
    assert groups[0].prompts[0].value == "Hello {{name}}"


@pytest.mark.usefixtures("patch_central_database")
async def test_estimate_counts_six_without_providers_writes_or_seed_rebuild(
    sqlite_instance: MemoryInterface,
) -> None:
    seeds = [_objective(f"goal {index}") for index in range(6)]
    await _store(sqlite_instance, *seeds)
    selection = await _selection(
        sqlite_instance, selection_key=NAMED, example_ids=[seed.id for seed in seeds], dataset_name=DATASET
    )
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=selection,
        memory=sqlite_instance,
    )
    scenario = _ExactScenario()
    scenario.set_params_from_args(args=resolved)
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock) as prepare,
        patch.object(SeedDatasetProvider, "fetch_dataset_async", new_callable=AsyncMock) as fetch_one,
        patch.object(SeedDatasetProvider, "fetch_datasets_async", new_callable=AsyncMock) as fetch_many,
        patch.object(MemoryInterface, "add_seeds_to_memory_async", new_callable=AsyncMock) as add_seeds,
        patch.object(SeedEntry, "get_seed", side_effect=AssertionError("get_seed")),
        patch.object(
            ExactExampleDatasetConfiguration,
            "get_attack_seed_groups_async",
            new_callable=AsyncMock,
            side_effect=AssertionError("groups"),
        ),
    ):
        estimate = await scenario.get_run_size_estimate_async()
    prepare.assert_not_called()
    fetch_one.assert_not_called()
    fetch_many.assert_not_called()
    add_seeds.assert_not_called()
    assert estimate.dataset_size.model_dump() == {"kind": "bounded", "value": 6}
    assert estimate.effective_datasets.max_total == "all"
    assert estimate.total_attack_count == 12
    assert estimate.status.value != "unavailable"
    assert "resolved example count" in (estimate.note or "")
    assert "Smaller datasets" not in (estimate.note or "")
    assert scenario.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Enabled


@pytest.mark.usefixtures("patch_central_database")
async def test_omitted_selection_keeps_named_dataset_defaults() -> None:
    datasets = ScenarioDatasetRequest(sources=[DatasetSourceInput(name="harmbench")])
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="garak.api_key",
        scenario_class=ApiKey,
        datasets=datasets,
    )
    assert resolved["dataset_overrides"] is datasets
    assert "dataset_config" not in resolved
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _ExactScenario
    registry.create_and_initialize_async = AsyncMock(return_value=MagicMock(spec=Scenario))
    service = ScenarioRunService()
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
    ):
        await service._prepare_run_async(request=RunScenarioRequest(scenario_name="test.exact", target_name="target"))
    saved = registry.create_and_initialize_async.call_args.kwargs["initial_metadata"][_LAUNCH_REQUEST_METADATA_KEY]
    assert "example_selection" not in saved


@pytest.mark.usefixtures("patch_central_database")
async def test_exact_selection_keeps_scorer_staleness_check(sqlite_instance: MemoryInterface) -> None:
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[seed.id], dataset_name=DATASET)
    scorer_registry = ScorerRegistry()
    scenario_registry = MagicMock(spec=ScenarioRegistry)
    scenario_registry.get_class.return_value = _ExactScenario
    scenario_registry.create_and_initialize_async = AsyncMock(return_value=MagicMock(spec=Scenario))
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
            example_selection=selection,
        )
        await service._prepare_run_async(request=request)
        init_kwargs = scenario_registry.create_and_initialize_async.call_args.kwargs
        assert init_kwargs["constructor_kwargs"] == {"objective_scorer": scorer}
        assert init_kwargs["dataset_config"].has_exact_population
        scorer_registry.instances.register(SubStringScorer(substring="changed"), name="custom", replace=True)
        with pytest.raises(ValueError, match="has changed"):
            await service._prepare_run_async(request=request)
        scenario_registry.create_and_initialize_async.assert_awaited_once()


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_request_round_trip_keeps_selection_and_a_new_launch_goes_stale(
    sqlite_instance: MemoryInterface,
) -> None:
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[seed.id], dataset_name=DATASET)
    assert "example_selection" in _LAUNCH_REQUEST_FIELDS
    assert "example_selection" in _OPTIONAL_LAUNCH_FIELDS
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _ExactScenario
    registry.create_and_initialize_async = AsyncMock(return_value=MagicMock(spec=Scenario))
    service = ScenarioRunService()
    request_model = RunScenarioRequest(
        scenario_name="test.exact",
        target_name="target",
        scoring_target_name="rubric-target",
        example_selection=selection,
    )
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
    ):
        await service._prepare_run_async(request=request_model)
        saved = registry.create_and_initialize_async.call_args.kwargs["initial_metadata"][_LAUNCH_REQUEST_METADATA_KEY]
        assert saved["example_selection"]["examples"][0]["fingerprint"] == selection.examples[0].fingerprint
        assert saved["scoring_target_name"] == "rubric-target"
        init_kwargs = registry.create_and_initialize_async.call_args.kwargs
        assert isinstance(init_kwargs["dataset_config"], ExactExampleDatasetConfiguration)
        assert init_kwargs["scoring_target"] is not None
        stored = MagicMock(spec=ScenarioResult)
        stored.id = uuid4()
        stored.metadata = {_LAUNCH_REQUEST_METADATA_KEY: saved}
        # An exact run has no named datasets, so its identity alone can't restore them.
        stored.scenario_identifier = MagicMock(techniques=["direct"], datasets=None, params={})
        stored.labels = {}
        stored.operation_id = None
        restored = service._restore_launch_request(stored=stored)
    assert restored.example_selection == selection
    assert restored.scoring_target_name == "rubric-target"
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
        patch.object(service, "_validate_rerun_references"),
    ):
        launch_configuration = await service.get_launch_configuration_async(str(stored.id))
    assert launch_configuration is not None
    assert launch_configuration.example_selection == selection
    assert launch_configuration.dataset_request is None
    await _mutate(sqlite_instance, seed.id, value="SECRET_REPLACEMENT_2757")
    with pytest.raises(DatasetExampleSelectionError, match="stale") as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            example_selection=restored.example_selection,
            memory=sqlite_instance,
        )
    assert caught.value.code == "stale"
    assert "SECRET_REPLACEMENT_2757" not in str(caught.value)
    # Resuming the saved run doesn't resolve the edited row again; the scenario runs its stored groups.
    with (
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
    resumed_config = registry.create_and_initialize_async.call_args.kwargs["dataset_config"]
    assert isinstance(resumed_config, ExactExampleDatasetConfiguration)
    assert resumed_config.get_size_budget().value == 0


@pytest.mark.usefixtures("patch_central_database")
async def test_rerun_reference_validation_reads_the_exact_population(sqlite_instance: MemoryInterface) -> None:
    seed = _objective("goal")
    await _store(sqlite_instance, seed)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[seed.id], dataset_name=DATASET)
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _ExactScenario
    registry.get_class_metadata.return_value.scenario_version = 7
    service = ScenarioRunService()
    stored = MagicMock(spec=ScenarioResult)
    stored.id = uuid4()
    stored.scenario_version = 7
    stored.metadata = {_LAUNCH_REFERENCES_METADATA_KEY: {}}
    request_model = RunScenarioRequest(scenario_name="test.exact", target_name="target", example_selection=selection)
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
        patch.object(service, "_restore_launch_request", return_value=request_model),
        patch.object(
            type(service._configuration_resolver), "resolve_readiness", return_value=ScenarioReadiness()
        ) as readiness,
    ):
        restored = await service.get_launch_configuration_async(str(stored.id))
        assert restored is not None
        assert restored.example_selection == selection
        rerun_config = readiness.call_args.kwargs["dataset_config"]
        assert isinstance(rerun_config, ExactExampleDatasetConfiguration)
        assert rerun_config.get_size_budget().value == 1

        await _mutate(sqlite_instance, seed.id, value="changed goal")
        readiness.reset_mock()
        with pytest.raises(DatasetExampleSelectionError, match="stale"):
            await service.get_launch_configuration_async(str(stored.id))
        readiness.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_sampling_stays_off_and_legacy_files_wait_until_launch(sqlite_instance: MemoryInterface) -> None:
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
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=selection,
        memory=sqlite_instance,
    )
    scenario = _ExactScenario()
    scenario.set_params_from_args(args=resolved)
    with patch.object(SeedEntry, "get_seed", side_effect=AssertionError("get_seed")):
        estimate = await scenario.get_run_size_estimate_async()
    assert estimate.dataset_size.model_dump()["value"] == 1
    config = scenario._dataset_config
    assert isinstance(config, ExactExampleDatasetConfiguration)
    with pytest.raises(DatasetExampleSelectionError, match="unsupported") as caught:
        await config.get_attack_seed_groups_async(apply_sampling=True)
    assert "pyrit-2757-template.yaml" in str(caught.value)


@pytest.mark.usefixtures("patch_central_database")
async def test_inspection_names_the_invalid_simulated_conversation_field(sqlite_instance: MemoryInterface) -> None:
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
    records = await sqlite_instance.get_seed_examples_by_ids_async(dataset_name=DATASET, example_ids=[group])
    config = ExactExampleDatasetConfiguration(examples=[(_reference(group), records[group])])
    with pytest.raises(DatasetExampleSelectionError, match="unsupported") as caught:
        config._build_selected_groups(inspect_only=True)
    assert "num_turns" in str(caught.value)


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_keeps_the_saved_selection_and_rejects_a_different_one(
    sqlite_instance: MemoryInterface,
) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group)
    prompt = _prompt("body", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    other = selection.model_copy(
        update={
            "examples": [
                selection.examples[0].model_copy(update={"fingerprint": "cd" * 32}),
            ]
        }
    )
    result_id = str(uuid4())
    saved = RunScenarioRequest(
        scenario_name="test.exact",
        target_name="target",
        example_selection=selection,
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
        with pytest.raises(DatasetExampleSelectionError, match="conflicting_mode") as caught:
            await service._example_selection_for_run_async(
                request=RunScenarioRequest(
                    scenario_name="test.exact",
                    target_name="target",
                    scenario_result_id=result_id,
                    example_selection=other,
                )
            )
        assert caught.value.code == "conflicting_mode"
        resumed = await service._example_selection_for_run_async(
            request=RunScenarioRequest(scenario_name="test.exact", target_name="target", scenario_result_id=result_id)
        )
    assert resumed == selection

    await _mutate(sqlite_instance, prompt.id, role="assistant")
    with pytest.raises(DatasetExampleSelectionError, match="stale") as stale:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            example_selection=resumed,
            memory=sqlite_instance,
        )
    assert stale.value.code == "stale"
    assert stale.value.example_id == group
    # Resume runs the seed groups stored with the run, so it doesn't resolve the selection again.
    with patch(
        "pyrit.backend.services.scenario_configuration_resolver.resolve_dataset_example_selection_async",
        new=AsyncMock(side_effect=AssertionError("resume must not re-resolve the selection")),
    ):
        resumed_kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.exact",
            scenario_class=_ExactScenario,
            example_selection=resumed,
            memory=sqlite_instance,
            resume=True,
        )
    assert isinstance(resumed_kwargs["dataset_config"], ExactExampleDatasetConfiguration)
    with pytest.raises(DatasetExampleSelectionError, match="stored with the run"):
        await resumed_kwargs["dataset_config"].get_attack_seed_groups_async(apply_sampling=True)


class _PlannedRowsScenario(Scenario):
    """Runs one technique and the baseline over the population, so the run plan lists every planned row."""

    BASELINE_ATTACK_POLICY = BaselineAttackPolicy.Enabled

    def __init__(self, *, scenario_result_id: str | None = None) -> None:
        super().__init__(
            version=1,
            technique_class=_Technique,
            objective_scorer=SubStringScorer(substring="yes"),
            default_dataset_config=DatasetAttackConfiguration(dataset_names=["unused-default"]),
            scenario_result_id=scenario_result_id,
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return build_matrix_atomic_attacks(context=context, objective_scorer=self._objective_scorer)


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
    selection = await _selection(
        sqlite_instance, selection_key=NAMED, example_ids=[group, other.id], dataset_name=DATASET
    )
    target = MockPromptTarget()

    async def _initialize(*, resume_id: str | None) -> _PlannedRowsScenario:
        kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.planned_rows",
            scenario_class=_PlannedRowsScenario,
            objective_target=target,
            example_selection=selection,
            memory=sqlite_instance,
            resume=resume_id is not None,
        )
        scenario = _PlannedRowsScenario(scenario_result_id=resume_id)
        scenario.set_params_from_args(args=kwargs)
        await scenario.initialize_async()
        return scenario

    registry = AttackTechniqueRegistry.get_registry_singleton()
    factory = AttackTechniqueFactory(name="direct", attack_class=PromptSendingAttack)
    with patch.object(registry, "get_factories_or_raise", return_value={"direct": factory}):
        original = await _initialize(resume_id=None)
    planned = [group.objective.value for attack in original._atomic_attacks for group in attack.seed_groups]
    assert len(original._atomic_attacks) == 2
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
    with pytest.raises(DatasetExampleSelectionError) as caught:
        await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.planned_rows",
            scenario_class=_PlannedRowsScenario,
            example_selection=selection,
            memory=sqlite_instance,
        )
    assert caught.value.example_id == group

    # Resume rebuilds from the seed groups stored with the run and continues with the planned rows.
    with patch.object(registry, "get_factories_or_raise", return_value={"direct": factory}):
        resumed = await _initialize(resume_id=original._scenario_result_id)
    assert resumed._build_run_plan() == original._build_run_plan()
    resumed_rows = [group.objective.value for attack in resumed._atomic_attacks for group in attack.seed_groups]
    assert resumed_rows == planned
    assert "EDITED_AFTER_LAUNCH_2757" not in resumed_rows


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_rejects_a_technique_that_would_now_skip_a_planned_example(
    sqlite_instance: MemoryInterface,
) -> None:
    """Resume holds no selected examples, so the planned groups identify the example a technique would drop."""
    group = uuid4()
    objective = _objective("planned goal", prompt_group_id=group)
    prompt = _prompt("planned body", prompt_group_id=group, sequence=1, role="user")
    other = _objective("second planned goal")
    await _store(sqlite_instance, objective, prompt, other)
    selection = await _selection(
        sqlite_instance, selection_key=NAMED, example_ids=[group, other.id], dataset_name=DATASET
    )
    target = MockPromptTarget()

    async def _initialize(*, resume_id: str | None) -> _PlannedRowsScenario:
        kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="test.planned_rows",
            scenario_class=_PlannedRowsScenario,
            objective_target=target,
            example_selection=selection,
            memory=sqlite_instance,
            resume=resume_id is not None,
        )
        scenario = _PlannedRowsScenario(scenario_result_id=resume_id)
        scenario.set_params_from_args(args=kwargs)
        await scenario.initialize_async()
        return scenario

    registry = AttackTechniqueRegistry.get_registry_singleton()
    direct = AttackTechniqueFactory(name="direct", attack_class=PromptSendingAttack)
    with patch.object(registry, "get_factories_or_raise", return_value={"direct": direct}):
        original = await _initialize(resume_id=None)

    objective_only = AttackTechniqueFactory(
        name="direct",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
    )
    with (
        patch.object(registry, "get_factories_or_raise", return_value={"direct": objective_only}),
        pytest.raises(DatasetExampleSelectionError, match="unsupported") as caught,
    ):
        await _initialize(resume_id=original._scenario_result_id)
    assert caught.value.selection_key == NAMED
    assert caught.value.example_id == group
    assert "planned body" not in str(caught.value)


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
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    parameters = {"include_context": False, "external_context_isolated": True}
    target = MockPromptTarget()
    scorer = SubStringScorer(substring="expected")

    async def _initialize(*, resume_id: str | None) -> AggregationLeakage:
        kwargs = await ScenarioConfigurationResolver.resolve_configuration_async(
            scenario_name="airt.aggregation_leakage",
            scenario_class=AggregationLeakage,
            objective_target=target,
            techniques=["prompt_sending"],
            example_selection=selection,
            scenario_params=parameters,
            memory=sqlite_instance,
            resume=resume_id is not None,
        )
        scenario = AggregationLeakage(objective_scorer=scorer, scenario_result_id=resume_id)
        scenario.set_params_from_args(args={**parameters, **kwargs})
        await scenario.initialize_async()
        return scenario

    original = await _initialize(resume_id=None)
    async with await sqlite_instance.get_session_async() as session:
        for seed in seeds:
            entry = await session.get(SeedEntry, seed.id)
            assert entry is not None
            await session.delete(entry)
        await session.commit()

    with patch.object(
        sqlite_instance,
        "get_seed_examples_by_ids_async",
        side_effect=AssertionError("resume must not read the selected rows"),
    ):
        resumed = await _initialize(resume_id=original._scenario_result_id)
    assert resumed._build_run_plan() == original._build_run_plan()
    assert [seed.value for seed in resumed._atomic_attacks[0].seed_groups[0].seeds] == [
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
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[seed.id], dataset_name=DATASET)
    stored = MagicMock(spec=ScenarioResult)
    stored.metadata = {}
    service = ScenarioRunService()
    with patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)):
        resumed = await service._example_selection_for_run_async(
            request=RunScenarioRequest(
                scenario_name="test.exact",
                target_name="target",
                scenario_result_id=str(uuid4()),
                example_selection=selection,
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
        assert await service._example_selection_for_run_async(request=request) is None
        with pytest.raises(DatasetExampleSelectionError, match="conflicting_mode"):
            await service._example_selection_for_run_async(
                request=request.model_copy(
                    update={"example_selection": DatasetExampleSelection(examples=[_reference()])}
                )
            )
        stored.metadata = {_LAUNCH_REQUEST_METADATA_KEY: {"example_selection": {"examples": "not-a-list"}}}
        with pytest.raises(ScenarioRunConflictError, match="saved exact example selection is invalid"):
            await service._example_selection_for_run_async(request=request)


@pytest.mark.usefixtures("patch_central_database")
async def test_non_objective_conditions_are_unsupported(sqlite_instance: MemoryInterface) -> None:
    group = uuid4()
    objective = _objective("goal", prompt_group_id=group)
    prompt = _prompt("body", prompt_group_id=group, sequence=1, role="user")
    await _store(sqlite_instance, objective, prompt)
    await _mutate(
        sqlite_instance,
        prompt.id,
        conditions=[AnswerMatches(correct_answer="yes").model_dump(mode="json")],
    )
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=selection,
        memory=sqlite_instance,
    )
    scenario = _ExactScenario()
    scenario.set_params_from_args(args=resolved)
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.dataset_size.model_dump()["value"] == 1
    with pytest.raises(DatasetExampleSelectionError, match="unsupported") as caught:
        await scenario._dataset_config.get_attack_seed_groups_async()
    assert caught.value.code == "unsupported"
    assert caught.value.example_id == group
    assert "conditions" in str(caught.value)
    assert "body" not in str(caught.value)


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
    found = await sqlite_instance.get_seed_examples_by_ids_async(dataset_name=DATASET, example_ids=[group])
    stored_prompt = next(member for member in found[group] if member.seed_type == "prompt")
    assert not stored_prompt.conditions
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=selection,
        memory=sqlite_instance,
    )
    groups = await resolved["dataset_config"].get_attack_seed_groups_async()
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
    selection = await _selection(
        sqlite_instance, selection_key=NAMED, example_ids=[parent_group, child_group], dataset_name=DATASET
    )
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact", scenario_class=_ExactScenario, example_selection=selection, memory=sqlite_instance
    )

    groups = await resolved["dataset_config"].get_attack_seed_groups_async()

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
async def test_non_objective_decomposition_is_unsupported(
    sqlite_instance: MemoryInterface, fields: dict[str, object]
) -> None:
    group = uuid4()
    prompt = _prompt("body", prompt_group_id=group)
    await _store(sqlite_instance, _objective("goal", prompt_group_id=group), prompt)
    await _mutate(sqlite_instance, prompt.id, **fields)
    selection = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[group], dataset_name=DATASET)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact", scenario_class=_ExactScenario, example_selection=selection, memory=sqlite_instance
    )

    with pytest.raises(DatasetExampleSelectionError, match="decomposition") as caught:
        await resolved["dataset_config"].get_attack_seed_groups_async()
    assert caught.value.code == "unsupported"
    assert caught.value.example_id == group


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_total": 1},
        {"max_per_dataset": 1},
        {"filters": {"harm_categories": ["violence"]}},
        {"fetch": DatasetFetchPolicy.ALWAYS},
    ],
    ids=["total-cap", "source-cap", "filter", "fetch"],
)
@pytest.mark.usefixtures("patch_central_database")
async def test_exact_configuration_rejects_population_changing_overrides(
    sqlite_instance: MemoryInterface, overrides: dict[str, Any]
) -> None:
    first, second = _objective("first"), _objective("second")
    await _store(sqlite_instance, first, second)
    selection = await _selection(
        sqlite_instance, selection_key=NAMED, example_ids=[first.id, second.id], dataset_name=DATASET
    )
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact", scenario_class=_ExactScenario, example_selection=selection, memory=sqlite_instance
    )
    config = resolved["dataset_config"].with_overrides(**overrides)
    with pytest.raises(DatasetExampleSelectionError, match="conflicting_mode"):
        await config.get_attack_seed_groups_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_group_construction_preserves_order_off_the_event_loop(sqlite_instance: MemoryInterface) -> None:
    first, second = _objective("first"), _objective("second")
    await _store(sqlite_instance, first, second)
    selection = await _selection(
        sqlite_instance, selection_key=NAMED, example_ids=[second.id, first.id], dataset_name=DATASET
    )
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=selection,
        memory=sqlite_instance,
    )
    config = resolved["dataset_config"]
    loop_thread = threading.get_ident()
    seen: dict[str, int] = {}
    original = ExactExampleDatasetConfiguration._build_selected_groups

    def wrapped(self: ExactExampleDatasetConfiguration) -> list:
        seen["thread"] = threading.get_ident()
        return original(self)

    with patch.object(ExactExampleDatasetConfiguration, "_build_selected_groups", wrapped):
        groups = await config.get_attack_seed_groups_async()
    assert seen["thread"] != loop_thread
    assert [group.objective.value for group in groups] == ["second", "first"]


@pytest.mark.usefixtures("patch_central_database")
async def test_exact_groups_stay_keyed_by_their_source_dataset(sqlite_instance: MemoryInterface) -> None:
    hate, violence = _objective("hate"), _objective("violence", dataset_name=OTHER)
    unnamed = SeedObjective(value="unnamed", dataset_name=None, added_by="test")
    await _store(sqlite_instance, hate, violence, unnamed)
    other = await _selection(sqlite_instance, selection_key=OTHER_KEY, example_ids=[violence.id], dataset_name=OTHER)
    named = await _selection(sqlite_instance, selection_key=NAMED, example_ids=[hate.id], dataset_name=DATASET)
    no_name = await _selection(sqlite_instance, selection_key=UNNAMED, example_ids=[unnamed.id], dataset_name=None)
    resolved = await ScenarioConfigurationResolver.resolve_configuration_async(
        scenario_name="test.exact",
        scenario_class=_ExactScenario,
        example_selection=DatasetExampleSelection(examples=other.examples + named.examples + no_name.examples),
        memory=sqlite_instance,
    )

    grouped = await resolved["dataset_config"].get_attack_groups_by_dataset_async()

    assert {name: [group.objective.value for group in groups] for name, groups in grouped.items()} == {
        OTHER: ["violence"],
        DATASET: ["hate"],
        "inline": ["unnamed"],
    }
    assert list(grouped) == [OTHER, DATASET, "inline"]
