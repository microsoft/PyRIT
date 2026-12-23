# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""HTTP coverage for exact seed-group estimate and launch preparation."""

import json
from collections.abc import AsyncIterator, Iterator
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from pyrit.backend.main import app
from pyrit.backend.services import get_scenario_service
from pyrit.backend.services.scenario_run_service import reset_scenario_run_service_async
from pyrit.backend.services.seed_group_fingerprint import seed_group_fingerprint
from pyrit.datasets import SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.models import ScenarioDatasetOptions, Seed, SeedGroupRequirements, SeedObjective, SeedPrompt
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    Scenario,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import SubStringScorer
from unit.mocks import MockPromptTarget

DATASET = "exact-route"
SCENARIO_NAME = "test.exact_selection_2757"
SELECTABLE_SCENARIO_NAME = "test.exact_selection_readiness_2757"
TARGET_NAME = "exact-target-2757"


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _RouteScenario(Scenario):
    prepared_counts: list[int] = []

    def __init__(self) -> None:
        super().__init__(
            version=1,
            technique_class=_Technique,
            objective_scorer=SubStringScorer(substring="yes"),
            default_dataset_config=DatasetAttackConfiguration(dataset_names=["unused-default"]),
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        type(self).prepared_counts.append(len(context.seed_groups))
        raise RuntimeError("stop before execution")


class _SelectableScenario(Scenario):
    """Requires one named dataset unless the population is an exact selection."""

    DATASET_OPTIONS = ScenarioDatasetOptions(min_selected=1)

    def __init__(self) -> None:
        super().__init__(
            version=1,
            technique_class=_Technique,
            objective_scorer=SubStringScorer(substring="yes"),
            default_dataset_config=DatasetAttackConfiguration(),
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return []


@pytest.fixture
def registered_route_scenario() -> Iterator[None]:
    registry = ScenarioRegistry.get_registry_singleton()
    targets = TargetRegistry.get_registry_singleton()
    registry.register_class(_RouteScenario, name=SCENARIO_NAME)
    registry.register_class(_SelectableScenario, name=SELECTABLE_SCENARIO_NAME)
    targets.instances.register(MockPromptTarget(), name=TARGET_NAME, replace=True)
    _RouteScenario.prepared_counts = []
    get_scenario_service.cache_clear()
    try:
        yield
    finally:
        registry._classes.pop(SCENARIO_NAME, None)
        registry._classes.pop(SELECTABLE_SCENARIO_NAME, None)
        registry._metadata_cache = None
        get_scenario_service.cache_clear()


@pytest.fixture
async def client(
    patch_central_database, compatibility_headers: dict[str, str], registered_route_scenario: None
) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with AsyncClient(
            transport=transport, base_url="http://test", headers=compatibility_headers
        ) as http_client:
            yield http_client
    finally:
        await reset_scenario_run_service_async()


async def _store(memory: MemoryInterface, *seeds: Seed) -> None:
    async with await memory.get_session_async() as session:
        session.add_all(SeedEntry(entry=seed) for seed in seeds)
        await session.commit()


async def _selection_body(memory: MemoryInterface, seeds: list[SeedObjective]) -> dict[str, object]:
    return await _selection_body_for(memory, [seed.id for seed in seeds])


async def _selection_body_for(memory: MemoryInterface, group_ids: list[UUID]) -> dict[str, object]:
    found = await memory.get_seed_group_members_by_ids_async(dataset_name=DATASET, group_ids=group_ids)
    return {
        "seed_group_selection": {
            "seed_groups": [
                {
                    "dataset_name": DATASET,
                    "group_id": str(group_id),
                    "fingerprint": seed_group_fingerprint(
                        dataset_name=DATASET, group_id=group_id, members=found[group_id]
                    ),
                }
                for group_id in group_ids
            ]
        }
    }


@pytest.mark.usefixtures("patch_central_database")
async def test_estimate_and_launch_use_six_seed_groups_until_one_changes(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    seeds = [SeedObjective(value=f"goal {index}", dataset_name=DATASET, added_by="test") for index in range(6)]
    await _store(sqlite_instance, *seeds)
    body = await _selection_body(sqlite_instance, seeds)
    with (
        patch.object(SeedDatasetProvider, "fetch_dataset_async", new_callable=AsyncMock) as fetch_one,
        patch.object(SeedDatasetProvider, "fetch_datasets_async", new_callable=AsyncMock) as fetch_many,
        patch.object(MemoryInterface, "add_seeds_to_memory_async", new_callable=AsyncMock) as add_seeds,
        patch.object(SeedEntry, "get_seed", side_effect=AssertionError("get_seed")),
    ):
        estimate = await client.post(f"/api/scenarios/catalog/{SCENARIO_NAME}/estimate", json=body)
        launch = await client.post(
            "/api/scenarios/runs",
            json={**body, "scenario_name": SCENARIO_NAME, "target_name": TARGET_NAME},
        )
    assert estimate.status_code == 200
    payload = estimate.json()
    assert payload["dataset_size"] == {"kind": "bounded", "value": 6}
    assert payload["effective_datasets"]["max_total"] == "all"
    assert payload["total_attack_count"] == 12
    assert payload["status"] == "approximate"
    assert launch.status_code == 500
    assert _RouteScenario.prepared_counts == [6]
    fetch_one.assert_not_called()
    fetch_many.assert_not_called()
    add_seeds.assert_not_called()

    async with await sqlite_instance.get_session_async() as session:
        entry = await session.get(SeedEntry, seeds[0].id)
        assert entry is not None
        entry.value = "changed goal"
        await session.commit()
    stale = await client.post(f"/api/scenarios/catalog/{SCENARIO_NAME}/estimate", json=body)
    assert stale.status_code == 409
    problem = stale.json()
    assert problem["detail"].startswith("stale:")
    assert problem["type"] == "/errors/seed-group-selection"
    assert problem["status"] == 409
    assert problem["code"] == "stale"
    assert problem["problems"][0]["dataset_name"] == DATASET
    assert problem["problems"][0]["group_id"] == str(seeds[0].id)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("objective_count", [0, 2])
async def test_estimate_and_launch_return_unsupported_instead_of_a_server_error(
    client: AsyncClient, sqlite_instance: MemoryInterface, objective_count: int
) -> None:
    group = uuid4()
    secret = f"SECRET_ROUTE_{objective_count}_2757"
    seeds = [
        SeedObjective(value=f"goal {index}", dataset_name=DATASET, prompt_group_id=group, added_by="test")
        for index in range(objective_count)
    ]
    seeds.append(
        SeedPrompt(value=secret, dataset_name=DATASET, prompt_group_id=group, sequence=1, role="user", added_by="test")
    )
    await _store(sqlite_instance, *seeds)
    found = await sqlite_instance.get_seed_group_members_by_ids_async(dataset_name=DATASET, group_ids=[group])
    body = {
        "seed_group_selection": {
            "seed_groups": [
                {
                    "dataset_name": DATASET,
                    "group_id": str(group),
                    "fingerprint": seed_group_fingerprint(dataset_name=DATASET, group_id=group, members=found[group]),
                }
            ]
        }
    }
    estimate = await client.post(f"/api/scenarios/catalog/{SCENARIO_NAME}/estimate", json=body)
    launch = await client.post(
        "/api/scenarios/runs",
        json={**body, "scenario_name": SCENARIO_NAME, "target_name": TARGET_NAME},
    )

    for response in (estimate, launch):
        assert response.status_code == 400
        problem = response.json()
        assert problem["detail"].startswith("unsupported:")
        assert problem["code"] == "unsupported"
        assert problem["problems"][0]["dataset_name"] == DATASET
        assert problem["problems"][0]["group_id"] == str(group)
        assert secret not in json.dumps(problem)
    assert _RouteScenario.prepared_counts == []


@pytest.mark.usefixtures("patch_central_database")
async def test_a_technique_conflict_runs_instead_of_returning_400(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    """The scenario's technique skips or adapts the seed group it can't run, as it would a dataset group."""
    group = uuid4()
    await _store(
        sqlite_instance,
        SeedObjective(value="conversation goal", dataset_name=DATASET, prompt_group_id=group, added_by="test"),
        SeedPrompt(value="turn", dataset_name=DATASET, prompt_group_id=group, sequence=0, role="user", added_by="test"),
    )
    lone = SeedObjective(value="goal", dataset_name=DATASET, added_by="test")
    await _store(sqlite_instance, lone)
    body = await _selection_body_for(sqlite_instance, [group, lone.id])
    objective_only = AttackTechniqueFactory(
        name="direct",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
    )
    registry = AttackTechniqueRegistry.get_registry_singleton()
    with patch.object(registry, "get_factories", return_value={"direct": objective_only}):
        estimate = await client.post(f"/api/scenarios/catalog/{SCENARIO_NAME}/estimate", json=body)
        launch = await client.post(
            "/api/scenarios/runs",
            json={**body, "scenario_name": SCENARIO_NAME, "target_name": TARGET_NAME},
        )

    assert estimate.status_code == 200
    assert estimate.json()["dataset_size"] == {"kind": "bounded", "value": 2}
    # The route scenario stops when it builds attacks, after the selection resolved.
    assert launch.status_code == 500
    assert _RouteScenario.prepared_counts == [2]


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_previews_the_population_the_run_would_use(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    seeds = [SeedObjective(value=f"goal {index}", dataset_name=DATASET, added_by="test") for index in range(2)]
    await _store(sqlite_instance, *seeds)
    body = await _selection_body(sqlite_instance, seeds)
    readiness_url = f"/api/scenarios/catalog/{SELECTABLE_SCENARIO_NAME}/readiness"

    default_view = await client.post(readiness_url, json={})
    assert default_view.status_code == 200
    assert any(issue["reason"] == "Select a dataset." for issue in default_view.json()["issues"])

    exact_view = await client.post(readiness_url, json=body)
    assert exact_view.status_code == 200
    assert all(issue["reason"] != "Select a dataset." for issue in exact_view.json()["issues"])

    async with await sqlite_instance.get_session_async() as session:
        entry = await session.get(SeedEntry, seeds[0].id)
        assert entry is not None
        entry.value = "changed goal"
        await session.commit()
    stale = await client.post(readiness_url, json=body)
    assert stale.status_code == 409
    problem = stale.json()
    assert problem["type"] == "/errors/seed-group-selection"
    assert problem["code"] == "stale"
    assert problem["problems"][0]["dataset_name"] == DATASET
    assert problem["problems"][0]["group_id"] == str(seeds[0].id)

    unsupported_body = {**body, "datasets": {"sources": [{"name": "other"}]}}
    conflicting = await client.post(readiness_url, json=unsupported_body)
    assert conflicting.status_code == 400
    assert conflicting.json()["code"] == "conflicting_mode"


@pytest.mark.usefixtures("patch_central_database")
async def test_oversized_selection_is_rejected_before_resolution(client: AsyncClient) -> None:
    seed_groups = [{"dataset_name": DATASET, "group_id": str(uuid4()), "fingerprint": "ab" * 32} for _ in range(101)]
    with patch(
        "pyrit.backend.services.scenario_configuration_resolver.ScenarioConfigurationResolver.resolve_configuration_async",
        new_callable=AsyncMock,
        side_effect=AssertionError("resolver"),
    ):
        response = await client.post(
            f"/api/scenarios/catalog/{SCENARIO_NAME}/estimate",
            json={"seed_group_selection": {"seed_groups": seed_groups}},
        )
    assert response.status_code == 422


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("path", "launch_fields"),
    [
        (f"/api/scenarios/catalog/{SCENARIO_NAME}/estimate", {}),
        # The launch form asks readiness with the estimate's request, so a renamed field must not pass there either.
        (f"/api/scenarios/catalog/{SCENARIO_NAME}/readiness", {}),
        ("/api/scenarios/runs", {"scenario_name": SCENARIO_NAME, "target_name": TARGET_NAME}),
    ],
)
async def test_the_earlier_selection_field_returns_422_instead_of_using_default_datasets(
    client: AsyncClient, path: str, launch_fields: dict[str, str]
) -> None:
    earlier_selection = {
        "examples": [
            {"selection_key": f"dataset:named:{DATASET}", "example_id": str(uuid4()), "fingerprint": "ab" * 32}
        ]
    }
    with (
        patch("pyrit.backend.routes.scenarios.get_scenario_service", side_effect=AssertionError("estimate")),
        patch("pyrit.backend.routes.scenarios.get_scenario_run_service", side_effect=AssertionError("launch")),
        patch(
            "pyrit.backend.routes.scenarios.ScenarioConfigurationResolver.resolve_readiness_async",
            side_effect=AssertionError("readiness"),
        ),
    ):
        response = await client.post(path, json={**launch_fields, "example_selection": earlier_selection})

    assert response.status_code == 422
    assert [(error["field"], error["code"]) for error in response.json()["errors"]] == [
        ("body.example_selection", "extra_forbidden")
    ]
