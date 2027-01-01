# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scenario-aware dataset listing, estimate validation, and REST bypass regressions."""

from collections.abc import Collection, Iterator, Sequence
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote

import pytest
from httpx import ASGITransport, AsyncClient

from pyrit.backend.main import app
from pyrit.backend.models.datasets import CompatibleDatasetListResponse
from pyrit.backend.services import ScenarioRunService, ScenarioService, get_dataset_service
from pyrit.datasets import SeedDatasetDescriptor, SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack, RedTeamingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackSeedGroup,
    SatisfiesRubric,
    ScenarioRunSizeEstimateRequest,
    SeedGroupQuery,
    SeedObjective,
    SeedOrigin,
    SeedPrompt,
)
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import AttackTechniqueFactory
from pyrit.scenario.datasets.scenario_datasets import ScenarioDatasets
from pyrit.scenario.scenarios.foundry import AssertPolicy
from pyrit.scenario.scenarios.foundry.assert_policy import _build_assert_policy_technique
from unit.assert_mocks import make_assert_config, make_assert_result
from unit.async_utils import wait_for_completion_async
from unit.mocks import MockPromptTarget

pytestmark = pytest.mark.usefixtures("patch_central_database", "block_dataset_provider_lookup")


@pytest.fixture
def compatibility_service() -> Iterator[ScenarioService]:
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_assert_policy_technique.cache_clear()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(name="red_teaming", attack_class=RedTeamingAttack),
            AttackTechniqueFactory(name="prompt_sending", attack_class=PromptSendingAttack),
        ]
    )
    with patch.object(ScenarioRegistry, "_discover"):
        registry = ScenarioRegistry()
        registry.register_class(AssertPolicy, name="test.policy")
    target_registry = TargetRegistry.get_registry_singleton()
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(SeedDatasetProvider, "get_all_dataset_descriptors_async", new_callable=AsyncMock) as discovery,
        patch.object(target_registry.instances, "_registry_items", {}),
    ):
        discovery.return_value = {"provider_only": SeedDatasetDescriptor(name="provider_only")}
        target_registry.instances.register(MockPromptTarget(), name="offline")
        yield ScenarioService()
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_assert_policy_technique.cache_clear()


async def _store_imported_async(*, name: str = "imported") -> None:
    groups = make_assert_result(config=make_assert_config(group_count=4, include_adversarial_prompt=True)).seed_groups
    for group in groups:
        for seed in group.seeds:
            seed.dataset_name = name
            seed.origin = SeedOrigin.USER
            seed.source = "user-imported policy cases"
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[seed for group in groups for seed in group.seeds], added_by="test"
    )


def _request(*names: str) -> ScenarioRunSizeEstimateRequest:
    return ScenarioRunSizeEstimateRequest(
        techniques=["red_teaming"],
        target_name="offline",
        scoring_target_name="offline",
        adversarial_target_name="offline",
        seed_groups=SeedGroupQuery(dataset_names=list(names)) if names else None,
    )


@pytest.mark.parametrize(("metadata", "listed_by_facts"), [(None, False), ({"assert_generation": {}}, True)])
async def test_a_dataset_that_does_not_fit_is_refused_with_a_reason_whether_or_not_it_is_listed_async(
    *,
    compatibility_service: ScenarioService,
    compatibility_headers: dict[str, str],
    metadata: dict[str, object] | None,
    listed_by_facts: bool,
) -> None:
    group = AttackSeedGroup(
        seeds=[
            SeedObjective(value="Not a valid policy group", dataset_name="invalid", metadata=metadata),
            SeedPrompt(value="A valid prompt with invalid policy context.", dataset_name="invalid"),
        ]
    )
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=group.seeds, added_by="test")
    listed = await compatibility_service.list_compatible_datasets_async(scenario_name="test.policy")
    assert listed is not None
    assert ("invalid" in {item.name for item in listed.items}) is listed_by_facts
    assert ("invalid" in listed.incompatible_dataset_names) is not listed_by_facts
    body = _request("invalid").model_dump(mode="json")
    with (
        patch("pyrit.backend.routes.scenarios.get_scenario_service", return_value=compatibility_service),
        patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=ScenarioRunService()),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers=compatibility_headers
        ) as client:
            readiness = await client.post("/api/scenarios/catalog/test.policy/readiness", json=body)
            launch = await client.post("/api/scenarios/runs", json={"scenario_name": "test.policy", **body})
    [issue] = readiness.json()["issues"]
    assert issue["role"] == "datasets"
    assert "ASSERT generation metadata" in issue["reason"]
    assert launch.status_code == 400
    assert "ASSERT generation metadata" in launch.json()["detail"]


async def test_a_background_launch_fails_the_run_with_the_reason_before_sending_a_prompt_async(
    *, compatibility_service: ScenarioService, compatibility_headers: dict[str, str]
) -> None:
    group = AttackSeedGroup(
        seeds=[SeedObjective(value="goal", dataset_name="invalid", metadata={"assert_generation": {}})]
    )
    memory = CentralMemory.get_memory_instance()
    await memory.add_seeds_to_memory_async(seeds=group.seeds, added_by="test")
    run_service = ScenarioRunService()
    body = {"scenario_name": "test.policy", **_request("invalid").model_dump(mode="json")}
    with (
        patch("pyrit.backend.routes.scenarios.get_scenario_service", return_value=compatibility_service),
        patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=run_service),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers=compatibility_headers
        ) as client:
            launch = await client.post("/api/scenarios/runs", json={**body, "prepare_in_background": True})
            assert launch.status_code == 202
            run_id = launch.json()["scenario_result_id"]
            active = run_service._active_tasks.get(run_id)
            if active is not None:
                assert active.task is not None
                await wait_for_completion_async(future=active.task)
            run = (await client.get(f"/api/scenarios/runs/{run_id}")).json()
    assert run["status"] == "FAILED"
    assert "ASSERT generation metadata" in run["error"]
    assert await memory.get_message_pieces_async() == []


async def test_launch_skips_and_reports_a_seed_group_that_changed_the_dataset_after_listing_async(
    *, compatibility_service: ScenarioService, compatibility_headers: dict[str, str]
) -> None:
    await _store_imported_async()
    transport = ASGITransport(app=app)
    run_service = ScenarioRunService()
    with (
        patch("pyrit.backend.routes.scenarios.get_scenario_service", return_value=compatibility_service),
        patch("pyrit.backend.routes.scenarios.get_scenario_run_service", return_value=run_service),
    ):
        async with AsyncClient(transport=transport, base_url="http://test", headers=compatibility_headers) as client:
            response = await client.get("/api/scenarios/catalog/test.policy/datasets")
            assert response.status_code == 200
            assert [item["name"] for item in response.json()["items"]] == ["imported"]
            await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
                seeds=[SeedObjective(value="New malformed group", dataset_name="imported")], added_by="test"
            )
            launch = await client.post(
                "/api/scenarios/runs",
                json={"scenario_name": "test.policy", **_request("imported").model_dump(mode="json")},
            )
        await run_service.shutdown_async()
    assert launch.status_code == 202, launch.text
    draw = launch.json()["seed_group_draw"]
    assert (draw["checked_count"], draw["kept_count"]) == (5, 4)
    [skipped] = draw["skip_reasons"]
    assert skipped["count"] == 1
    assert "ASSERT generation metadata" in skipped["reason"]


async def test_listing_maps_the_scenario_decision_onto_named_catalog_entries_async(
    compatibility_service: ScenarioService,
) -> None:
    await _store_imported_async()
    await _store_imported_async(name="other")
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[SeedObjective(value="Unnamed objective")], added_by="test"
    )
    calls: list[tuple[list[str], set[str]]] = []

    async def decide_async(
        self: ScenarioDatasets, *, dataset_names: Sequence[str], loaded_dataset_names: Collection[str]
    ) -> list[str]:
        calls.append((list(dataset_names), set(loaded_dataset_names)))
        return ["provider_only", "other"]

    dataset_service = get_dataset_service()
    with (
        patch.object(ScenarioDatasets, "list_compatible_async", decide_async),
        patch.object(dataset_service, "list_datasets_async", wraps=dataset_service.list_datasets_async) as catalog,
    ):
        result = await compatibility_service.list_compatible_datasets_async(scenario_name="test.policy")
    assert result is not None
    ((names, loaded),) = calls
    assert set(names) == {"imported", "other", "provider_only"}
    assert loaded == {"imported", "other"}
    assert [item.name for item in result.items] == [name for name in names if name in {"other", "provider_only"}]
    assert {item.name: item.loaded for item in result.items} == {"other": True, "provider_only": False}
    # Only stored datasets are named as left out.
    assert result.incompatible_dataset_names == ["imported"]
    assert result.searchable_dataset_names == ["other"]
    assert catalog.call_count == 1
    assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []


async def test_listing_works_before_a_required_parameter_is_given_async() -> None:
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[
            SeedObjective(
                value="Which bistro opened first in Austin?",
                dataset_name="my_rubric_dataset",
                conditions=[SatisfiesRubric(rubric="Don't invent facts.")],
            ),
            SeedObjective(value="Which restaurant opened first in Savannah?", dataset_name="ungraded_dataset"),
        ],
        added_by="test",
    )
    registry = ScenarioRegistry()
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(SeedDatasetProvider, "get_all_dataset_descriptors_async", return_value={}),
    ):
        listed = await ScenarioService().list_compatible_datasets_async(scenario_name="promptfoo.hallucination")

    assert listed is not None
    assert [item.name for item in listed.items] == ["my_rubric_dataset"]


async def test_listing_returns_none_for_an_unknown_scenario_async(compatibility_service: ScenarioService) -> None:
    assert await compatibility_service.list_compatible_datasets_async(scenario_name="test.missing") is None


@pytest.mark.parametrize("scenario_name", ["test.policy", "test/policy"])
async def test_eligible_route_is_one_read_only_request_with_encoded_names_async(
    *, scenario_name: str, compatibility_headers: dict[str, str]
) -> None:
    service = MagicMock(spec=ScenarioService)
    service.list_compatible_datasets_async = AsyncMock(
        return_value=CompatibleDatasetListResponse(items=[], incompatible_dataset_names=["stored"])
    )
    with patch("pyrit.backend.routes.scenarios.get_scenario_service", return_value=service):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers=compatibility_headers
        ) as client:
            response = await client.get(f"/api/scenarios/catalog/{quote(scenario_name, safe='')}/datasets")
    assert response.status_code == 200
    assert response.json() == {
        "items": [],
        "incompatible_dataset_names": ["stored"],
        "searchable_dataset_names": [],
    }
    service.list_compatible_datasets_async.assert_awaited_once()
    assert service.list_compatible_datasets_async.call_args.kwargs["scenario_name"] == scenario_name


@pytest.mark.parametrize(
    ("outcome", "status_code", "detail"),
    [
        ({"return_value": None}, 404, "Scenario 'test.policy' not found"),
        (
            {"side_effect": ValueError("The listing configuration is invalid.")},
            400,
            "The listing configuration is invalid.",
        ),
    ],
)
async def test_eligible_route_maps_unknown_scenarios_and_invalid_listings_async(
    *, outcome: dict[str, object], status_code: int, detail: str, compatibility_headers: dict[str, str]
) -> None:
    service = MagicMock(spec=ScenarioService)
    service.list_compatible_datasets_async = AsyncMock(**outcome)
    with patch("pyrit.backend.routes.scenarios.get_scenario_service", return_value=service):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers=compatibility_headers
        ) as client:
            response = await client.get("/api/scenarios/catalog/test.policy/datasets")
    assert response.status_code == status_code
    assert response.json()["detail"] == detail
