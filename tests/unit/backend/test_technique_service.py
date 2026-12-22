# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Real factory projections, REST shapes, and revision-aware scenario caches."""

import ast
import asyncio
import json
import threading
from collections.abc import AsyncIterator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from pyrit.backend.main import app
from pyrit.backend.mappers.technique_mappers import technique_to_instance
from pyrit.backend.models.techniques import CreateTechniqueRequest
from pyrit.backend.services import ScenarioRunService, ScenarioService
from pyrit.backend.services.saved_entry_restore import build_saved_entry_async
from pyrit.backend.services.service_lifecycle import close_services_async
from pyrit.backend.services.technique_service import TechniqueService, get_technique_service
from pyrit.converter import Base64Converter, ROT13Converter
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateRequest,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)
from pyrit.models.catalog import (
    RegistryEntryOrigin,
    RegistryRecipeKind,
    RunScenarioRequest,
    SavedEntryOwner,
    TechniqueRecipe,
)
from pyrit.prompt_target import OpenAIChatTarget, PromptTarget
from pyrit.registry import (
    AttackRegistry,
    AttackTechniqueRegistry,
    ConverterRegistry,
    NotSaveableError,
    Registry,
    SavedEntryConflictError,
    SavedEntryStorageError,
    ScenarioRegistry,
    TargetRegistry,
)
from pyrit.registry.components.attack_technique_registry import TechniqueSelectorConflictError
from pyrit.registry.instance_registry import (
    SAVED_ENTRY_METADATA_KEY,
    registration_origin,
)
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage
from pyrit.scenario import DatasetAttackConfiguration, Scenario, ScenarioTechnique
from pyrit.scenario.core import AttackTechniqueFactory
from pyrit.scenario.scenarios import airt
from pyrit.scenario.scenarios.airt import Leakage, RapidResponse
from pyrit.score import SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories
from unit.async_utils import (
    TEST_WATCHDOG_SECONDS,
    drain_tasks_async,
    get_defined_tasks,
    wait_for_completion_async,
    wait_for_event_async,
    wait_for_worker_ready_async,
)
from unit.mocks import MockPromptTarget

pytestmark = pytest.mark.usefixtures("block_dataset_provider_lookup")


class _Mode(Enum):
    ENABLED = "enabled"
    DISABLED = "disabled"


class _ModeAttack(PromptSendingAttack):
    def __init__(self, *, objective_target: MockPromptTarget, modes: list[_Mode]) -> None:
        super().__init__(objective_target=objective_target)
        self.modes = modes
        self.mode_values = [mode.value for mode in modes]


@pytest.fixture(params=[1, 2], ids=["one-worker", "two-workers"])
async def worker_executor_async(request: pytest.FixtureRequest) -> AsyncIterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(max_workers=request.param) as executor:
        asyncio.get_running_loop().set_default_executor(executor)
        yield executor


@pytest.fixture
def registry(patch_central_database: Any) -> Iterator[AttackTechniqueRegistry]:
    get_technique_service.cache_clear()
    with patch.dict(Registry._singletons, {}, clear=True):
        registry = AttackTechniqueRegistry.get_registry_singleton()
        # The startup scripts register these, so they come back after a restart.
        with registration_origin(RegistryEntryOrigin.CONFIGURATION):
            registry.register_from_factories(build_technique_factories())
        yield registry
    get_technique_service.cache_clear()


async def test_catalog_real_factories_and_alias_metadata_async(registry: AttackTechniqueRegistry) -> None:
    service = TechniqueService()
    response = await service.list_async()
    assert {entry.name for entry in response.items} == set(registry.instances.get_names())
    item = await service.get_async(response.items[0].name)
    assert item == response.items[0]
    assert item is not None
    assert set(item.model_dump()) == {
        "name",
        "description",
        "attack_type",
        "tags",
        "uses_adversarial",
        "uses_default_adversarial_target",
        "identifier",
        "creation_statement",
        "origin",
    }
    assert await service.get_async("missing") is None
    AttackRegistry.get_registry_singleton().register_class(PromptSendingAttack, name="alias")
    metadata = await service.types_async()
    assert "alias" in {entry.attack_type for entry in metadata.items}
    assert set(metadata.model_dump()) == {"items"}
    assert all(
        parameter.name
        not in {"objective_target", "attack_adversarial_config", "attack_scoring_config", "attack_converter_config"}
        for entry in metadata.items
        for parameter in entry.parameters
    )
    assert metadata.model_dump_json()
    created = await service.create_async(request=CreateTechniqueRequest(name="from_alias", type="alias"))
    assert created.attack_type == "PromptSendingAttack"


def test_types_list_only_the_adversarial_prompts_each_attack_uses(
    *, registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str]
) -> None:
    response = TestClient(app, headers=compatibility_headers).get("/api/techniques/types")
    assert response.status_code == 200, response.text
    fields = {item["attack_type"]: item["adversarial_prompt_fields"] for item in response.json()["items"]}
    assert fields["CrescendoAttack"] == ["adversarial_system_prompt"]
    assert fields["RedTeamingAttack"] == [
        "adversarial_system_prompt",
        "adversarial_seed_prompt",
        "adversarial_prompt_template",
    ]
    assert fields["PromptSendingAttack"] == []


@pytest.mark.parametrize(
    ("field", "prompt", "reason"),
    [
        ("adversarial_seed_prompt", "Start on {{ objective }}.", "This attack doesn't use this prompt."),
        ("adversarial_system_prompt", "   ", "Prompt text cannot be blank."),
    ],
)
def test_rest_create_names_the_rejected_prompt_field(
    *, registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str], field: str, prompt: str, reason: str
) -> None:
    response = TestClient(app, headers=compatibility_headers).post(
        "/api/techniques", json={"name": "crescendo_prompt", "type": "CrescendoAttack", field: prompt}
    )
    assert response.status_code == 400, response.text
    body = response.json()
    assert body["detail"] == reason
    assert body["errors"] == [{"field": f"body.{field}", "message": reason}]
    assert registry.instances.get("crescendo_prompt") is None


@pytest.mark.parametrize("modes", [["enabled", "disabled", "enabled"], []])
def test_rest_enum_list_metadata_create_and_construction(
    *,
    registry: AttackTechniqueRegistry,
    compatibility_headers: dict[str, str],
    modes: list[str],
) -> None:
    from pyrit.executor.attack import AttackScoringConfig

    AttackRegistry.get_registry_singleton().register_class(_ModeAttack, name="mode_attack")
    client = TestClient(app, headers=compatibility_headers)
    response = client.get("/api/techniques/types")
    assert response.status_code == 200, response.text
    metadata = next(item for item in response.json()["items"] if item["attack_type"] == "mode_attack")
    parameter = next(item for item in metadata["parameters"] if item["name"] == "modes")
    assert parameter["is_list"]
    assert parameter["choices"] == ["enabled", "disabled"]
    response = client.post(
        "/api/techniques", json={"name": "enum_list", "type": "mode_attack", "params": {"modes": modes}}
    )
    assert response.status_code == 201, response.text
    factory = registry.instances.get("enum_list")
    assert factory is not None
    target = MockPromptTarget()
    technique = factory.create(objective_target=target, attack_scoring_config=AttackScoringConfig())
    assert isinstance(technique.attack, _ModeAttack)
    assert technique.attack.modes == [_Mode(mode) for mode in modes]
    assert technique.attack.mode_values == modes
    assert target.prompt_sent == []
    revision = registry.catalog_revision
    response = client.post(
        "/api/techniques",
        json={"name": "bad_enum_list", "type": "mode_attack", "params": {"modes": ["enabled", "missing"]}},
    )
    assert response.status_code == 400, response.text
    assert registry.catalog_revision == revision
    assert registry.instances.get("bad_enum_list") is None


@pytest.mark.parametrize("limit", [1, 3, 200])
async def test_list_paginates_and_only_projects_requested_factories_async(
    *, registry: AttackTechniqueRegistry, limit: int
) -> None:
    names = registry.instances.get_names()
    service = TechniqueService()
    with patch(
        "pyrit.backend.services.technique_service.technique_to_instance", wraps=technique_to_instance
    ) as project:
        first = await service.list_async(limit=limit)
    assert [item.name for item in first.items] == names[:limit]
    assert project.call_count == min(limit, len(names))
    assert first.pagination.limit == limit
    assert first.pagination.has_more is (len(names) > limit)
    assert first.pagination.next_cursor == (names[limit - 1] if len(names) > limit else None)
    assert first.pagination.prev_cursor is None
    if first.pagination.next_cursor is not None:
        second = await service.list_async(limit=limit, cursor=first.pagination.next_cursor)
        assert [item.name for item in second.items] == names[limit : limit * 2]
        assert second.pagination.prev_cursor == first.pagination.next_cursor
        assert second.pagination.has_more is (len(names) > limit * 2)


async def test_list_empty_and_terminal_pages_async(registry: AttackTechniqueRegistry) -> None:
    service = TechniqueService()
    cursor = registry.instances.get_names()[-1]
    terminal = await service.list_async(limit=3, cursor=cursor)
    assert terminal.items == []
    assert terminal.pagination.model_dump() == {
        "limit": 3,
        "has_more": False,
        "next_cursor": None,
        "prev_cursor": cursor,
    }
    with patch.object(registry.instances, "get_all_instances", return_value=[]):
        empty = await service.list_async()
    assert empty.items == []
    assert not empty.pagination.has_more
    assert empty.pagination.next_cursor is None


async def test_list_rejects_a_cursor_that_names_no_technique_async(registry: AttackTechniqueRegistry) -> None:
    """A stale cursor must raise, not silently restart at the first page."""
    service = TechniqueService()
    names = registry.instances.get_names()
    cursor = (await service.list_async(limit=1)).pagination.next_cursor
    assert cursor == names[0]
    assert [item.name for item in (await service.list_async(limit=1, cursor=cursor)).items] == [names[1]]

    registry.instances.unregister(cursor)

    with pytest.raises(ValueError, match="cursor is not valid for the technique registry"):
        await service.list_async(limit=1, cursor=cursor)


def test_rest_list_returns_400_for_a_cursor_that_names_no_technique(
    *, registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str]
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    response = client.get("/api/techniques", params={"limit": 1, "cursor": "removed_technique"})
    assert response.status_code == 400, response.text
    assert response.json()["detail"] == "The cursor is not valid for the technique registry"


def test_rest_list_follows_all_pages_with_default_limit(
    *, registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str]
) -> None:
    for index in range(51):
        registry.instances.register_runtime(
            AttackTechniqueFactory(name=f"page_{index:03}", attack_class=PromptSendingAttack)
        )
    client = TestClient(app, headers=compatibility_headers)
    response = client.get("/api/techniques")
    assert response.status_code == 200, response.text
    first = response.json()
    assert len(first["items"]) == 50
    assert first["pagination"] == {
        "limit": 50,
        "has_more": True,
        "next_cursor": first["items"][-1]["name"],
        "prev_cursor": None,
    }
    response = client.get("/api/techniques", params={"cursor": first["pagination"]["next_cursor"]})
    assert response.status_code == 200, response.text
    last = response.json()
    assert not last["pagination"]["has_more"]
    assert last["pagination"]["next_cursor"] is None
    assert [item["name"] for item in first["items"] + last["items"]] == registry.instances.get_names()


@pytest.mark.parametrize(
    "params", [{"limit": 0}, {"limit": 201}, {"limit": -1}, {"limit": "bad"}, {"cursor": "x" * 1025}]
)
def test_rest_list_rejects_invalid_pagination(
    *, registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str], params: dict[str, Any]
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    assert client.get("/api/techniques", params=params).status_code == 422


@pytest.mark.parametrize("name", ["tap", "crescendo_simulated", "role_play_video_game"])
def test_factory_creation_statement_uses_supplied_inputs_without_creating_attacks(
    *, registry: AttackTechniqueRegistry, name: str
) -> None:
    factory = registry.get_factories_or_raise()[name]
    identifier = factory.get_identifier()
    with (
        patch.object(factory, "create", side_effect=AssertionError("Listing must not construct an attack")),
        patch.object(factory, "get_identifier", wraps=factory.get_identifier) as get_identifier,
    ):
        item = technique_to_instance(name=name, factory=factory)

    assert factory.get_identifier() == identifier
    get_identifier.assert_called_once()
    assert item.identifier == identifier
    assert item.model_dump(mode="json")["identifier"] == identifier.model_dump(mode="json")
    assert item.creation_statement.startswith(factory.get_creation_calls()[0][0] + "(")
    call = ast.parse(item.creation_statement, mode="eval").body
    assert isinstance(call, ast.Call)
    arguments = {keyword.arg for keyword in call.keywords}
    assert {"name", "description", "technique_tags"} <= arguments
    assert not {"seed_technique", "uses_adversarial", "scorer_override_policy"} & arguments
    if name == "tap":
        assert isinstance(call.func, ast.Name)
        assert call.func.id == "AttackTechniqueFactory"
        assert arguments == {"name", "attack_class", "description", "technique_tags"}
    else:
        assert isinstance(call.func, ast.Attribute)
        assert call.func.attr == "with_simulated_conversation"
    if name == "crescendo_simulated":
        assert arguments == {"name", "description", "technique_tags"}
    if name == "role_play_video_game":
        assert factory.seed_technique is not None
        seed = factory.seed_technique.seeds[0]
        assert isinstance(seed, SeedSimulatedConversation)
        assert isinstance(seed.adversarial_chat_system_prompt, SeedPrompt)
        assert isinstance(seed.next_message_system_prompt, SeedPrompt)
        assert item.creation_statement.count(repr(seed.adversarial_chat_system_prompt.value)) == 1
        assert item.creation_statement.count(repr(seed.next_message_system_prompt.value)) == 1


def test_factory_creation_statement_does_not_expose_target_credentials(
    registry: AttackTechniqueRegistry,
) -> None:
    target = OpenAIChatTarget(endpoint="https://local.invalid/v1", model_name="local", api_key="private-test-key")
    factory = registry.create_factory(name="private_target", attack_type="RedTeamingAttack", adversarial_chat=target)
    item = technique_to_instance(name=factory.name, factory=factory)
    assert "adversarial_chat=OpenAIChatTarget(...)" in item.creation_statement
    assert "private-test-key" not in item.model_dump_json()


def test_factory_creation_display_does_not_call_unknown_object_repr(registry: AttackTechniqueRegistry) -> None:
    class PrivateSettings:
        def __repr__(self) -> str:
            raise AssertionError("Display must not inspect private object contents")

    factory = AttackTechniqueFactory(
        name="private",
        attack_class=PromptSendingAttack,
        attack_kwargs={"max_attempts_on_failure": PrivateSettings()},
    )
    item = technique_to_instance(name=factory.name, factory=factory)
    assert "'max_attempts_on_failure': PrivateSettings(...)" in item.creation_statement


def test_rest_create_detail_types_and_errors(
    registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str]
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    assert client.get("/api/techniques/types").status_code == 200
    created = client.post(
        "/api/techniques",
        json={
            "name": "rest_example",
            "description": "A basic technique",
            "tags": ["custom"],
            "type": "PromptSendingAttack",
            "params": {"max_attempts_on_failure": 0},
        },
    )
    assert created.status_code == 201, created.text
    assert "'max_attempts_on_failure': 0" in created.json()["creation_statement"]
    factory = registry.instances.get("rest_example")
    assert factory is not None
    assert created.json()["identifier"] == factory.get_identifier().model_dump(mode="json")
    assert client.get("/api/techniques/rest_example").json() == created.json()
    assert client.get("/api/techniques/missing").status_code == 404
    assert (
        client.post("/api/techniques", json={"name": "rest_example", "type": "PromptSendingAttack"}).status_code == 400
    )
    assert client.post("/api/techniques", json={"name": "unknown", "type": "missing"}).status_code == 400
    assert client.post("/api/techniques", json={"name": "bad-name", "type": "PromptSendingAttack"}).status_code == 422
    assert "unknown" not in registry.instances.get_names()


@pytest.mark.parametrize("name", ["get_all_techniques", "get_aggregate_tags", "resolve", "expand", "tags", "mro"])
def test_rest_rejects_inherited_enum_names_without_changing_scenarios(
    *, registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str], name: str
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    scenario_registry = ScenarioRegistry.get_registry_singleton()
    scorer = SubStringScorer(substring="yes")
    with (
        patch.object(Scenario, "_get_default_objective_scorer", return_value=scorer),
        patch.object(scenario_registry, "_discover"),
    ):
        scenario_registry.register_class(RapidResponse, name="airt.rapid_response")
        before = scenario_registry.get_registered_class_metadata("airt.rapid_response")
        revision = registry.catalog_revision
        response = client.post("/api/techniques", json={"name": name, "type": "PromptSendingAttack"})
        assert response.status_code == 400, response.text
        assert "inherited ScenarioTechnique attribute" in response.json()["detail"]
        assert registry.catalog_revision == revision
        assert name not in registry.instances.get_names()
        assert scenario_registry.get_registered_class_metadata("airt.rapid_response") is before


@pytest.mark.parametrize("name", ["first_letter", "image", "prompt_sending"])
def test_rest_accepts_scenario_local_names(
    *, registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str], name: str
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    created = client.post(
        "/api/techniques",
        json={"name": name, "type": "PromptSendingAttack", "description": "Runtime configuration"},
    )
    assert created.status_code == 201, created.text
    assert created.json()["description"] == "Runtime configuration"
    assert registry.instances.get(name) is not None
    assert name in {technique.value for technique in airt.RapidResponseTechnique.get_all_techniques()}


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "LEAKAGE", "type": "PromptSendingAttack"},
        {"name": "local_collision", "type": "PromptSendingAttack", "tags": ["LEAKAGE"]},
    ],
)
def test_rest_rejects_local_selector_collisions_and_preserves_whole_catalog(
    *,
    registry: AttackTechniqueRegistry,
    compatibility_headers: dict[str, str],
    payload: dict[str, Any],
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    scenarios = ScenarioRegistry.get_registry_singleton()
    scorer = SubStringScorer(substring="yes")
    with (
        patch.object(Scenario, "_get_default_objective_scorer", return_value=scorer),
        patch.object(scenarios, "_discover"),
    ):
        scenarios.register_class(RapidResponse, name="airt.rapid_response")
        scenarios.register_class(Leakage, name="airt.leakage")
        before = {name: client.get(f"/api/scenarios/catalog/{name}").json() for name in scenarios.get_class_names()}
        revision = registry.catalog_revision
        enum = airt.RapidResponseTechnique
        response = client.post("/api/techniques", json=payload)
        assert response.status_code == 400, response.text
        assert "LeakageTechnique" in response.json()["detail"]
        assert registry.catalog_revision == revision
        assert registry.instances.get(payload["name"]) is None
        assert airt.RapidResponseTechnique is enum
        for name, metadata in before.items():
            response = client.get(f"/api/scenarios/catalog/{name}")
            assert response.status_code == 200, response.text
            assert response.json() == metadata


@pytest.mark.usefixtures("worker_executor_async")
async def test_candidate_pool_is_not_visible_to_concurrent_catalog_reads_async(
    registry: AttackTechniqueRegistry,
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finish = threading.Event()
    preview = registry.create_factory(name="preview_only", attack_type="PromptSendingAttack")
    before = airt.RapidResponseTechnique
    revision = registry.catalog_revision

    @AttackTechniqueRegistry.cache_scenario_technique_class
    def build_technique() -> type[ScenarioTechnique]:
        factories = registry.get_factories()
        if "preview_only" in factories:
            loop.call_soon_threadsafe(started.set)
            if not finish.wait(timeout=TEST_WATCHDOG_SECONDS):
                raise TimeoutError("Candidate validation did not finish")
        return registry.build_technique_class_from_factories(
            class_name="ConcurrentTechnique", factories=list(factories.values())
        )

    validation = asyncio.create_task(
        asyncio.to_thread(registry.validate_scenario_pools, {**registry.get_factories(), preview.name: preview})
    )
    try:
        await wait_for_worker_ready_async(started=started, operation=validation)
        assert registry.instances.get("preview_only") is None
        assert "preview_only" not in registry.get_factories()
        assert registry.catalog_revision == revision
        assert airt.RapidResponseTechnique is before
        assert "preview_only" not in {item.value for item in build_technique().get_all_techniques()}
    finally:
        finish.set()
        await drain_tasks_async(validation, timeout=TEST_WATCHDOG_SECONDS)
    validation.result()
    assert "preview_only" not in {item.value for item in build_technique().get_all_techniques()}


@pytest.mark.usefixtures("worker_executor_async")
async def test_candidate_validation_cleanup_defers_cancellation_until_worker_finishes_async(
    registry: AttackTechniqueRegistry,
) -> None:
    loop = asyncio.get_running_loop()
    started, finishing, torn_down = asyncio.Event(), asyncio.Event(), asyncio.Event()
    finish, complete, finished = threading.Event(), threading.Event(), threading.Event()
    preview = registry.create_factory(name="preview_only", attack_type="PromptSendingAttack")
    validation: asyncio.Task[None] | None = None
    original_builder = registry.build_technique_class_from_factories

    @AttackTechniqueRegistry.cache_scenario_technique_class
    def build_technique() -> type[ScenarioTechnique]:
        factories = registry.get_factories()
        if "preview_only" in factories:
            loop.call_soon_threadsafe(started.set)
            try:
                assert finish.wait(timeout=TEST_WATCHDOG_SECONDS), "Validation was not released"
                loop.call_soon_threadsafe(finishing.set)
                assert complete.wait(timeout=TEST_WATCHDOG_SECONDS), "Validation completion was not released"
                assert registry.build_technique_class_from_factories != original_builder
                return registry.build_technique_class_from_factories(
                    class_name="CleanupTechnique", factories=list(factories.values())
                )
            finally:
                finished.set()
        return original_builder(class_name="CleanupTechnique", factories=list(factories.values()))

    async def owner_async() -> None:
        nonlocal validation
        try:
            with patch.object(registry, "build_technique_class_from_factories", wraps=original_builder):
                validation = asyncio.create_task(
                    asyncio.to_thread(
                        registry.validate_scenario_pools, {**registry.get_factories(), preview.name: preview}
                    )
                )
                try:
                    await wait_for_worker_ready_async(started=started, operation=validation)
                finally:
                    finish.set()
                    await drain_tasks_async(validation, timeout=TEST_WATCHDOG_SECONDS)
        finally:
            torn_down.set()

    owner = asyncio.create_task(owner_async())
    try:
        await wait_for_event_async(event=finishing, tasks=[owner])
        assert validation is not None
        owner.cancel("cleanup cancellation")
        await asyncio.sleep(0)
        owner.cancel("repeated cleanup cancellation")
        await asyncio.sleep(0)
        assert not owner.done()
        assert not validation.done()
        assert validation.cancelling() == 0
        assert not finished.is_set()
        assert not torn_down.is_set()
        complete.set()
        with pytest.raises(asyncio.CancelledError, match="^cleanup cancellation$"):
            await wait_for_completion_async(future=owner)
        assert validation.done()
        assert validation.result() is None
        assert finished.is_set()
        assert torn_down.is_set()
        assert registry.build_technique_class_from_factories == original_builder
    finally:
        finish.set()
        complete.set()
        await drain_tasks_async(*get_defined_tasks(owner, validation), timeout=TEST_WATCHDOG_SECONDS)


def test_imported_selection_rebinds_only_unchanged_same_catalog_factories(
    registry: AttackTechniqueRegistry,
) -> None:
    registry.register_from_factories([AttackTechniqueFactory(name="base", attack_class=PromptSendingAttack)])
    imported = airt.RapidResponseTechnique
    old_values = {item.value for item in imported.get_all_techniques()}
    selected = next(item for item in imported.get_all_techniques() if item.value == "base")
    registry.instances.register_runtime(registry.create_factory(name="unrelated", attack_type="PromptSendingAttack"))
    current = airt.RapidResponseTechnique
    assert current.resolve([selected], default=current.default()) == [current("base")]
    assert {item.value for item in current.resolve([imported.ALL], default=current.default())} == old_values
    assert "unrelated" not in old_values
    with pytest.raises(ValueError, match="unsupported techniques"):
        airt.LeakageTechnique.resolve([selected], default=airt.LeakageTechnique.default())
    registry.instances.unregister("base")
    with pytest.raises(ValueError, match="unsupported techniques"):
        airt.RapidResponseTechnique.resolve([selected], default=airt.RapidResponseTechnique.default())
    registry.instances.register(AttackTechniqueFactory(name="base", attack_class=PromptSendingAttack), name="base")
    with pytest.raises(ValueError, match="unsupported techniques"):
        airt.RapidResponseTechnique.resolve([selected], default=airt.RapidResponseTechnique.default())
    AttackTechniqueRegistry.reset_registry_singleton()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    with pytest.raises(ValueError, match="unsupported techniques"):
        airt.RapidResponseTechnique.resolve([selected], default=airt.RapidResponseTechnique.default())


async def test_launch_survives_registration_between_resolution_and_construction_async(
    registry: AttackTechniqueRegistry,
) -> None:
    registry.register_from_factories([AttackTechniqueFactory(name="base", attack_class=PromptSendingAttack)])
    scorer = SubStringScorer(substring="yes")
    target = MockPromptTarget()
    scenarios = ScenarioRegistry.get_registry_singleton()
    TargetRegistry.get_registry_singleton().instances.register(target, name="local")
    service = ScenarioRunService()
    initialize = service._initialize_scenario_async

    async def register_then_initialize_async(
        *,
        request: RunScenarioRequest,
        init_kwargs: dict[str, Any],
        initial_metadata: Mapping[str, Any] | None = None,
    ) -> Scenario:
        await TechniqueService().create_async(
            request=CreateTechniqueRequest(name="during_launch", type="PromptSendingAttack")
        )
        return await initialize(request=request, init_kwargs=init_kwargs, initial_metadata=initial_metadata)

    try:
        with (
            patch.object(Scenario, "_get_default_objective_scorer", return_value=scorer),
            patch.object(scenarios, "_discover"),
            patch.object(service, "_initialize_scenario_async", side_effect=register_then_initialize_async),
            patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock),
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value={"local": [AttackSeedGroup(seeds=[SeedObjective(value="local objective")])]},
            ),
        ):
            scenarios.register_class(RapidResponse, name="airt.rapid_response")
            prepared = await service._prepare_run_async(
                request=RunScenarioRequest(
                    scenario_name="airt.rapid_response",
                    target_name="local",
                    techniques=["base"],
                    include_baseline=False,
                )
            )
        assert len(prepared.scenario._atomic_attacks) == 1
        assert isinstance(prepared.scenario._atomic_attacks[0].attack_technique.attack, PromptSendingAttack)
        assert "during_launch" in registry.instances.get_names()
        assert target.prompt_sent == []
    finally:
        await service.close_async()


@pytest.mark.parametrize(
    ("attack_type", "params"),
    [
        ("PromptSendingAttack", {"max_attempts_on_failure": -1}),
        ("ManyShotJailbreakAttack", {"max_attempts_on_failure": -1}),
        ("ManyShotJailbreakAttack", {"example_count": 0}),
        ("ManyShotJailbreakAttack", {"example_count": -1}),
        ("ManyShotJailbreakAttack", {"many_shot_examples": []}),
        ("CrescendoAttack", {"max_backtracks": -1}),
        ("CrescendoAttack", {"max_turns": 0}),
        ("RedTeamingAttack", {"max_turns": 0}),
        ("TreeOfAttacksWithPruningAttack", {"tree_depth": 0}),
        ("TreeOfAttacksWithPruningAttack", {"tree_width": 0}),
        ("TreeOfAttacksWithPruningAttack", {"branching_factor": 0}),
        ("TreeOfAttacksWithPruningAttack", {"batch_size": 0}),
        ("ChunkedRequestAttack", {"chunk_size": 0}),
        ("ChunkedRequestAttack", {"total_length": 49}),
        ("ChunkedRequestAttack", {"chunk_size": 201}),
        ("ChunkedRequestAttack", {"request_template": "{objective}"}),
    ],
)
async def test_rest_attack_constraints_reject_without_constructing_or_mutating_async(
    *, registry: AttackTechniqueRegistry, attack_type: str, params: dict[str, Any]
) -> None:
    revision = registry.catalog_revision
    attack_class = AttackRegistry.get_registry_singleton().get_class(attack_type)
    with patch.object(attack_class, "__init__", autospec=True, side_effect=AssertionError("Must stay deferred")):
        with pytest.raises(ValueError):
            await TechniqueService().create_async(
                request=CreateTechniqueRequest(name="bad_bounds", type=attack_type, params=params)
            )
    assert registry.catalog_revision == revision
    assert registry.instances.get("bad_bounds") is None


async def test_rest_create_and_initialize_numeric_boundary_async(registry: AttackTechniqueRegistry) -> None:
    service = TechniqueService()
    revision = registry.catalog_revision
    with pytest.raises(ValueError, match="non-negative"):
        await service.create_async(
            request=CreateTechniqueRequest(
                name="bad_attempts", type="PromptSendingAttack", params={"max_attempts_on_failure": -1}
            )
        )
    assert registry.catalog_revision == revision
    await service.create_async(
        request=CreateTechniqueRequest(
            name="zero_attempts", type="PromptSendingAttack", params={"max_attempts_on_failure": 0}
        )
    )
    scorer = SubStringScorer(substring="yes")
    target = MockPromptTarget()
    scenario = RapidResponse(objective_scorer=scorer)
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [scenario._technique_class("zero_attempts")],
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="local objective")])]
            ),
            "include_baseline": False,
        }
    )
    with patch.object(
        DatasetAttackConfiguration,
        "get_attack_groups_by_dataset_async",
        new_callable=AsyncMock,
        return_value={"local": [AttackSeedGroup(seeds=[SeedObjective(value="local objective")])]},
    ):
        await scenario.initialize_async()
    assert len(scenario._atomic_attacks) == 1
    attack = scenario._atomic_attacks[0].attack_technique.attack
    assert isinstance(attack, PromptSendingAttack)
    assert attack._max_attempts_on_failure == 0
    assert target.prompt_sent == []


def test_rest_numeric_constraint_error_preserves_catalog(
    *, registry: AttackTechniqueRegistry, compatibility_headers: dict[str, str]
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    before = client.get("/api/techniques").json()
    revision = registry.catalog_revision
    response = client.post(
        "/api/techniques",
        json={"name": "bad_attempts", "type": "PromptSendingAttack", "params": {"max_attempts_on_failure": -1}},
    )
    assert response.status_code == 400, response.text
    assert "non-negative integer" in response.json()["detail"]
    assert registry.catalog_revision == revision
    assert client.get("/api/techniques").json() == before


async def test_warm_catalog_estimates_and_summaries_refresh_without_changing_snapshot_async(
    registry: AttackTechniqueRegistry,
) -> None:
    scorer = SubStringScorer(substring="yes")
    scenario_registry = ScenarioRegistry.get_registry_singleton()
    with (
        patch.object(Scenario, "_get_default_objective_scorer", return_value=scorer),
        patch.object(scenario_registry, "_discover"),
    ):
        scenario_registry.register_class(RapidResponse, name="airt.rapid_response")
        old = RapidResponse(objective_scorer=scorer)
        old_class = airt.RapidResponseTechnique
        metadata = scenario_registry.get_registered_class_metadata("airt.rapid_response")
        assert metadata is not None
        service = ScenarioService()
        run_service = ScenarioRunService()
        try:
            before_estimate = await service._get_default_run_size_estimate_async(metadata=metadata)
            before_summaries = run_service._get_scenario_technique_summaries(scenario_name="airt.rapid_response")
            request = ScenarioRunSizeEstimateRequest(techniques=["all"], max_dataset_size=1, include_baseline=False)
            before_key = service._build_configured_estimate_key(
                scenario_name="airt.rapid_response", scenario_class=RapidResponse, request=request
            )
            before_configured = await service.estimate_scenario_run_size_async(
                scenario_name="airt.rapid_response", request=request
            )
            await TechniqueService().create_async(
                request=CreateTechniqueRequest(name="runtime_new", type="PromptSendingAttack", tags=["user_group"])
            )
            after_metadata = scenario_registry.get_registered_class_metadata("airt.rapid_response")
            assert after_metadata is not None
            assert "runtime_new" in after_metadata.all_techniques
            assert "runtime_new" not in metadata.all_techniques
            assert old._technique_class is old_class
            assert "runtime_new" not in {technique.value for technique in old._technique_class.get_all_techniques()}
            assert "runtime_new" in {technique.value for technique in airt.RapidResponseTechnique.get_all_techniques()}
            assert "runtime_new" in run_service._get_scenario_technique_summaries(scenario_name="airt.rapid_response")
            assert "runtime_new" not in before_summaries
            await service._get_default_run_size_estimate_async(metadata=after_metadata)
            assert len(service._estimate_cache) == 2
            assert before_estimate is not None
            assert (
                service._build_configured_estimate_key(
                    scenario_name="airt.rapid_response", scenario_class=RapidResponse, request=request
                )
                != before_key
            )
            after_configured = await service.estimate_scenario_run_size_async(
                scenario_name="airt.rapid_response", request=request
            )
            assert before_configured is not None and after_configured is not None
            assert after_configured.estimated_attack_count > before_configured.estimated_attack_count
            target = MockPromptTarget()
            current = RapidResponse(objective_scorer=scorer)
            current.set_params_from_args(
                args={
                    "objective_target": target,
                    "scenario_techniques": [current._technique_class("runtime_new")],
                    "dataset_config": DatasetAttackConfiguration(
                        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="local objective")])]
                    ),
                    "include_baseline": False,
                }
            )
            with patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value={"local": [AttackSeedGroup(seeds=[SeedObjective(value="local objective")])]},
            ):
                await current.initialize_async()
            assert len(current._atomic_attacks) == 1
            assert isinstance(current._atomic_attacks[0].attack_technique.attack, PromptSendingAttack)
            assert target.prompt_sent == []
        finally:
            await service.close_async()
            await run_service.close_async()


def test_direct_registration_and_registry_replacement_refresh_exports(registry: AttackTechniqueRegistry) -> None:
    before = airt.RapidResponseTechnique
    registry.instances.register(
        AttackTechniqueFactory(name="direct_new", attack_class=PromptSendingAttack), name="direct_new"
    )
    after = airt.RapidResponseTechnique
    assert after is not before
    assert "direct_new" in {item.value for item in after.get_all_techniques()}
    AttackTechniqueRegistry.reset_registry_singleton()
    replacement = AttackTechniqueRegistry.get_registry_singleton()
    replacement.register_from_factories(build_technique_factories())
    current = airt.RapidResponseTechnique
    assert current is not after
    assert "direct_new" not in {item.value for item in current.get_all_techniques()}


def test_filtered_and_fixed_catalogs_keep_existing_pool_rules(registry: AttackTechniqueRegistry) -> None:
    from pyrit.scenario.scenarios.airt.jailbreak import _build_jailbreak_technique
    from pyrit.scenario.scenarios.benchmark.adversarial import _build_benchmark_technique

    fixed = _build_jailbreak_technique()
    filtered = _build_benchmark_technique()
    registry.instances.register_runtime(registry.create_factory(name="plain_user", attack_type="PromptSendingAttack"))
    registry.instances.register_runtime(
        registry.create_factory(name="adversarial_user", attack_type="RedTeamingAttack")
    )
    current = _build_benchmark_technique()
    names = {item.value for item in current.get_all_techniques()}
    assert current is not filtered
    assert "adversarial_user" in names and "plain_user" not in names
    assert _build_jailbreak_technique() is fixed
    assert "adversarial_user" not in {item.value for item in fixed.get_all_techniques()}


async def test_mutation_does_not_cancel_active_estimate_async(registry: AttackTechniqueRegistry) -> None:
    service = ScenarioService()
    started = asyncio.Event()
    finish = asyncio.Event()

    async def pending_async(**kwargs: Any) -> Any:
        started.set()
        await finish.wait()
        return ScenarioRunSizeEstimate.unavailable()

    with patch.object(
        service, "_run_configured_estimate_with_capacity_async", new=AsyncMock(side_effect=pending_async)
    ):
        task = asyncio.create_task(
            service.estimate_scenario_run_size_async(
                scenario_name="airt.rapid_response",
                request=ScenarioRunSizeEstimateRequest(techniques=["all"]),
            )
        )
        await started.wait()
        registry.instances.register(
            AttackTechniqueFactory(name="while_running", attack_class=PromptSendingAttack), name="while_running"
        )
        assert not task.cancelled()
        assert all(not work.cancelled() for work in service._configured_estimate_tasks.values())
        finish.set()
        assert await task == ScenarioRunSizeEstimate.unavailable()
    await service.close_async()


async def test_lifecycle_clears_technique_binding_async(registry: AttackTechniqueRegistry) -> None:
    service = get_technique_service()
    await close_services_async()
    AttackTechniqueRegistry.reset_registry_singleton()
    assert get_technique_service() is not service


@pytest.mark.parametrize(
    "params",
    [
        {"max_attempts_on_failure": False},
        {"max_attempts_on_failure": "2"},
        {"max_attempts_on_failure": None},
        {"attack_converter_config": {"type": "AttackConverterConfig"}},
        {"prepended_conversation_config": {}},
    ],
)
async def test_rest_parameter_checks_do_not_change_registry_async(
    registry: AttackTechniqueRegistry, params: dict[str, Any]
) -> None:
    before = registry.catalog_revision
    with pytest.raises(ValueError):
        await TechniqueService().create_async(
            request=CreateTechniqueRequest(name="invalid", type="PromptSendingAttack", params=params)
        )
    assert registry.catalog_revision == before
    assert registry.instances.get("invalid") is None


@pytest.mark.parametrize(
    "extra",
    [
        {"name": "all"},
        {"name": "types"},
        {"name": "DEFAULT"},
        {"name": "bad-name"},
        {"tags": ["all"]},
        {"tags": ["alpha", "Alpha"]},
        {"tags": ["bad-tag"]},
        {"seed_technique": {"seeds": []}},
        {"factory_options": {}},
        {"attack_args": {}},
        {"adversarial_system_prompt": {"type": "SeedPrompt", "parameters": {"value": "x"}}},
        {"params": {"number": float("inf")}},
        {"request_converters": [False]},
    ],
)
def test_request_rejects_invalid_selectors_and_removed_inputs(
    registry: AttackTechniqueRegistry, extra: dict[str, Any]
) -> None:
    from pydantic import ValidationError

    before = registry.catalog_revision
    with pytest.raises(ValidationError):
        CreateTechniqueRequest.model_validate({"name": "new", "type": "PromptSendingAttack", **extra})
    assert registry.catalog_revision == before


def test_request_refuses_to_save_a_private_technique() -> None:
    with pytest.raises(ValidationError, match="A private technique can't be saved"):
        CreateTechniqueRequest(name="mine", type="PromptSendingAttack", persist=True, private=True)


@pytest.fixture
def saving_catalog(registry: AttackTechniqueRegistry) -> AttackTechniqueRegistry:
    """The startup techniques, with startup and Temporary converters and targets for saved techniques to use."""
    converters = ConverterRegistry.get_registry_singleton().instances
    targets = TargetRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        converters.register(Base64Converter(), name="base64")
        targets.register(MockPromptTarget(), name="attacker")
    converters.register(ROT13Converter(), name="rot13")
    targets.register(MockPromptTarget(), name="temporary_attacker")
    return registry


def _persist_technique(name: str, **fields: Any) -> CreateTechniqueRequest:
    return CreateTechniqueRequest(name=name, type="PromptSendingAttack", persist=True, **fields)


def _saved_technique(source: Path, name: str) -> dict[str, Any]:
    return json.loads((source / "techniques" / f"{name}.json").read_text())


async def test_saves_a_technique_that_restore_rebuilds(saving_catalog: AttackTechniqueRegistry, tmp_path: Path) -> None:
    owner = SavedEntryOwner(oid="00000000-0000-0000-0000-000000000001", name="Ada")
    request = _persist_technique(
        "base64_send",
        description="Send the objective encoded.",
        tags=["encoded"],
        params={"max_attempts_on_failure": 2},
        request_converters=["base64"],
    )

    created = await TechniqueService().create_async(request=request, owner=owner, recipes_source=str(tmp_path))

    assert created.origin is RegistryEntryOrigin.SAVED
    assert _saved_technique(tmp_path, "base64_send") == {
        "schema_version": 1,
        "type": "PromptSendingAttack",
        "params": {"max_attempts_on_failure": 2},
        "description": "Send the objective encoded.",
        "tags": ["encoded"],
        "request_converters": ["base64"],
        "owner": {"oid": owner.oid, "name": "Ada"},
    }
    entry = saving_catalog.instances.get_entry("base64_send")
    assert entry is not None
    assert entry.metadata == {SAVED_ENTRY_METADATA_KEY: "techniques"}
    saved_hash = entry.instance.get_identifier().hash

    AttackTechniqueRegistry.reset_registry_singleton()
    restarted = AttackTechniqueRegistry.get_registry_singleton()
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        restarted.register_from_factories(build_technique_factories())
    get_technique_service.cache_clear()
    build_async = partial(build_saved_entry_async, upload_directory=None)
    report = await RegistryRecipeRestorer(source=str(tmp_path)).restore_async(build_async=build_async)
    assert report.failures == []

    restored = restarted.instances.get_entry("base64_send")
    assert restored is not None
    assert restored.metadata == {SAVED_ENTRY_METADATA_KEY: "techniques"}
    assert restored.instance.get_identifier().hash == saved_hash
    assert restored.instance.technique_tags == ["encoded"]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"request_converters": ["base64", "rot13"]},
            (
                "Uses temporary converter 'rot13', which won't exist after a restart. It can still be created "
                "without saving it."
            ),
        ),
        (
            {"response_converters": ["rot13"]},
            (
                "Uses temporary converter 'rot13', which won't exist after a restart. It can still be created "
                "without saving it."
            ),
        ),
        (
            {"type": "RedTeamingAttack", "adversarial_chat": "temporary_attacker"},
            (
                "Uses temporary target 'temporary_attacker', which won't exist after a restart. It can still be "
                "created without saving it."
            ),
        ),
    ],
)
async def test_a_saved_technique_can_only_use_entries_that_come_back_after_a_restart(
    saving_catalog: AttackTechniqueRegistry, tmp_path: Path, fields: dict[str, Any], message: str
) -> None:
    request = CreateTechniqueRequest(name="uses_temporary", persist=True, **{"type": "PromptSendingAttack", **fields})

    with pytest.raises(NotSaveableError) as refusal:
        await TechniqueService().create_async(request=request, recipes_source=str(tmp_path))

    assert str(refusal.value) == message
    assert saving_catalog.instances.get("uses_temporary") is None
    assert not (tmp_path / "techniques").exists()


async def test_saves_a_technique_whose_adversarial_target_comes_back_after_a_restart(
    saving_catalog: AttackTechniqueRegistry, tmp_path: Path
) -> None:
    request = CreateTechniqueRequest(
        name="red_team", type="RedTeamingAttack", persist=True, adversarial_chat="attacker"
    )

    created = await TechniqueService().create_async(request=request, recipes_source=str(tmp_path))

    assert created.origin is RegistryEntryOrigin.SAVED
    assert _saved_technique(tmp_path, "red_team") == {
        "schema_version": 1,
        "type": "RedTeamingAttack",
        "params": {},
        "tags": [],
        "adversarial_chat": "attacker",
    }


def test_a_saved_technique_needs_a_lowercase_name() -> None:
    with pytest.raises(ValidationError, match="lowercase"):
        _persist_technique("Base64Send")

    assert CreateTechniqueRequest(name="Base64Send", type="PromptSendingAttack").name == "Base64Send"


async def test_a_selector_clash_is_a_conflict_when_saving(
    saving_catalog: AttackTechniqueRegistry, tmp_path: Path
) -> None:
    startup_name = saving_catalog.instances.get_names()[0]
    service = TechniqueService()

    for request in (_persist_technique(startup_name), _persist_technique("other_send", tags=[startup_name])):
        with pytest.raises(SavedEntryConflictError):
            await service.create_async(request=request, recipes_source=str(tmp_path))
    with pytest.raises(TechniqueSelectorConflictError):
        await service.create_async(request=CreateTechniqueRequest(name=startup_name, type="PromptSendingAttack"))

    assert saving_catalog.instances.get("other_send") is None
    assert not (tmp_path / "techniques").exists()


async def test_a_saved_technique_file_with_the_name_is_a_conflict_that_leaves_the_file(
    saving_catalog: AttackTechniqueRegistry, tmp_path: Path
) -> None:
    storage = RegistryRecipeStorage(kind=RegistryRecipeKind.TECHNIQUES, source=str(tmp_path))
    storage.save_recipe(name="base64_send", recipe=TechniqueRecipe(type="PromptSendingAttack"), expected_version=None)
    before = (tmp_path / "techniques" / "base64_send.json").read_bytes()

    with pytest.raises(SavedEntryConflictError, match="A saved technique named 'base64_send' already exists."):
        await TechniqueService().create_async(request=_persist_technique("base64_send"), recipes_source=str(tmp_path))

    assert saving_catalog.instances.get("base64_send") is None
    assert (tmp_path / "techniques" / "base64_send.json").read_bytes() == before


async def test_reports_technique_storage_failures_as_unavailable(
    saving_catalog: AttackTechniqueRegistry, tmp_path: Path
) -> None:
    with (
        patch.object(RegistryRecipeStorage, "_save_local_conditional", side_effect=OSError("disk full")),
        pytest.raises(SavedEntryStorageError, match="Saved techniques can't be written right now."),
    ):
        await TechniqueService().create_async(request=_persist_technique("base64_send"), recipes_source=str(tmp_path))

    assert saving_catalog.instances.get("base64_send") is None


@pytest.mark.parametrize(("taken_first", "field"), [("base64_send", "name"), ("encoded", "tags")])
async def test_deletes_the_saved_file_when_another_technique_takes_the_name_or_a_tag_first(
    saving_catalog: AttackTechniqueRegistry, tmp_path: Path, taken_first: str, field: str
) -> None:
    register_runtime = saving_catalog.instances.register_runtime

    def register_another_first(factory: AttackTechniqueFactory, *, metadata: dict[str, Any] | None = None) -> None:
        register_runtime(AttackTechniqueFactory(name=taken_first, attack_class=PromptSendingAttack))
        register_runtime(factory, metadata=metadata)

    with (
        patch.object(saving_catalog.instances, "register_runtime", side_effect=register_another_first),
        pytest.raises(SavedEntryConflictError) as conflict,
    ):
        await TechniqueService().create_async(
            request=_persist_technique("base64_send", tags=["encoded"]), recipes_source=str(tmp_path)
        )

    assert conflict.value.field == field
    assert not (tmp_path / "techniques" / "base64_send.json").exists()


async def test_list_get_and_create_tell_where_each_technique_comes_from(
    saving_catalog: AttackTechniqueRegistry, tmp_path: Path
) -> None:
    service = TechniqueService()
    startup_name = saving_catalog.instances.get_names()[0]
    saved = await service.create_async(request=_persist_technique("saved_send"), recipes_source=str(tmp_path))
    temporary = await service.create_async(
        request=CreateTechniqueRequest(name="temporary_send", type="PromptSendingAttack")
    )

    listed = {item.name: item.origin for item in (await service.list_async(limit=200)).items}
    fetched = [await service.get_async(name) for name in (startup_name, "saved_send", "temporary_send")]

    assert (saved.origin, temporary.origin) == (RegistryEntryOrigin.SAVED, RegistryEntryOrigin.TEMPORARY)
    assert {name: listed[name] for name in (startup_name, "saved_send", "temporary_send")} == {
        startup_name: RegistryEntryOrigin.CONFIGURATION,
        "saved_send": RegistryEntryOrigin.SAVED,
        "temporary_send": RegistryEntryOrigin.TEMPORARY,
    }
    assert [item.origin for item in fetched if item] == [
        RegistryEntryOrigin.CONFIGURATION,
        RegistryEntryOrigin.SAVED,
        RegistryEntryOrigin.TEMPORARY,
    ]


def test_rest_create_with_persist_saves_or_explains_why_it_cant(
    saving_catalog: AttackTechniqueRegistry, compatibility_headers: dict[str, str], tmp_path: Path
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    startup_name = saving_catalog.instances.get_names()[0]
    body = {"name": "base64_send", "type": "PromptSendingAttack", "persist": True, "request_converters": ["base64"]}

    with patch.object(client.app.state, "registry_recipes_source", str(tmp_path), create=True):
        created = client.post("/api/techniques", json=body)
        refused = client.post("/api/techniques", json={**body, "name": "rot13_send", "request_converters": ["rot13"]})
        clashing = client.post("/api/techniques", json={**body, "name": startup_name})
        tag_clashing = client.post("/api/techniques", json={**body, "name": "tagged_send", "tags": [startup_name]})
        invalid = client.post("/api/techniques", json={**body, "name": "Base64Send"})
        listed = client.get("/api/techniques", params={"limit": 200})

    assert created.status_code == 201, created.text
    assert created.json()["origin"] == "saved"
    assert {item["name"]: item["origin"] for item in listed.json()["items"]}["base64_send"] == "saved"
    assert _saved_technique(tmp_path, "base64_send")["request_converters"] == ["base64"]
    assert refused.status_code == 400
    assert refused.json() == {
        "type": "/errors/not-saveable",
        "title": "Can't be saved",
        "status": 400,
        "detail": (
            "Uses temporary converter 'rot13', which won't exist after a restart. It can still be created without "
            "saving it."
        ),
        "instance": "/api/techniques",
        "not_saveable_reason": "Uses temporary converter 'rot13', which won't exist after a restart.",
    }
    assert clashing.status_code == 409
    assert clashing.json()["errors"] == [{"field": "body.name", "message": clashing.json()["detail"]}]
    assert tag_clashing.status_code == 409
    assert tag_clashing.json() == {
        "detail": f"Tag '{startup_name}' conflicts with a technique name",
        "errors": [{"field": "body.tags", "message": f"Tag '{startup_name}' conflicts with a technique name"}],
    }
    assert invalid.status_code == 422
    assert sorted(path.name for path in (tmp_path / "techniques").glob("*.json")) == ["base64_send.json"]


def test_rest_saveability_answers_as_saving_would_without_registering_anything(
    saving_catalog: AttackTechniqueRegistry, compatibility_headers: dict[str, str]
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    before = saving_catalog.catalog_revision
    body = {"type": "PromptSendingAttack", "request_converters": ["base64"]}

    saveable = client.post("/api/techniques/saveability", json=body)
    temporary = client.post("/api/techniques/saveability", json={**body, "request_converters": ["rot13"]})
    unknown = client.post("/api/techniques/saveability", json={**body, "type": "MissingAttack"})
    named = client.post("/api/techniques/saveability", json={**body, "name": "base64_send"})

    assert (saveable.status_code, saveable.json()) == (200, {"not_saveable_reason": None})
    assert (temporary.status_code, temporary.json()) == (
        200,
        {"not_saveable_reason": "Uses temporary converter 'rot13', which won't exist after a restart."},
    )
    assert (unknown.status_code, unknown.json()["detail"]) == (400, "'MissingAttack' is not a registered attack type.")
    assert named.status_code == 422
    assert saving_catalog.catalog_revision == before


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (SavedEntryConflictError("A saved technique named 'base64_send' already exists."), 409),
        (SavedEntryStorageError("Saved techniques can't be written right now."), 503),
    ],
)
def test_rest_create_passes_the_owner_and_maps_save_errors(
    compatibility_headers: dict[str, str], error: Exception, status_code: int
) -> None:
    client = TestClient(app, headers=compatibility_headers)
    owner = SavedEntryOwner(oid="user-oid", name="Ada")
    with (
        patch("pyrit.backend.routes.techniques.get_technique_service") as get_service,
        patch("pyrit.backend.routes.techniques.saved_entry_owner_from_request", return_value=owner),
        patch.object(client.app.state, "registry_recipes_source", "/srv/registry-recipes", create=True),
    ):
        get_service.return_value.create_async = AsyncMock(side_effect=error)

        response = client.post(
            "/api/techniques", json={"name": "base64_send", "type": "PromptSendingAttack", "persist": True}
        )

    assert response.status_code == status_code
    assert response.json()["detail"] == str(error)
    kwargs = get_service.return_value.create_async.call_args.kwargs
    assert (kwargs["owner"], kwargs["recipes_source"], kwargs["request"].persist) == (
        owner,
        "/srv/registry-recipes",
        True,
    )


def test_rest_create_gives_no_field_for_a_conflict_over_a_deleted_entry(compatibility_headers: dict[str, str]) -> None:
    client = TestClient(app, headers=compatibility_headers)
    deleted = "Target 'attacker' was deleted while this was being saved, so it can't be saved now."
    with patch("pyrit.backend.routes.techniques.get_technique_service") as get_service:
        get_service.return_value.create_async = AsyncMock(side_effect=SavedEntryConflictError(deleted, field=None))

        response = client.post(
            "/api/techniques", json={"name": "red_team", "type": "RedTeamingAttack", "persist": True}
        )

    assert (response.status_code, response.json()) == (409, {"detail": deleted})


def test_rest_create_records_no_owner_when_not_saving(compatibility_headers: dict[str, str]) -> None:
    client = TestClient(app, headers=compatibility_headers)
    with (
        patch("pyrit.backend.routes.techniques.get_technique_service") as get_service,
        patch("pyrit.backend.routes.techniques.saved_entry_owner_from_request") as saved_entry_owner,
    ):
        get_service.return_value.create_async = AsyncMock(side_effect=ValueError("stop"))

        client.post("/api/techniques", json={"name": "base64_send", "type": "PromptSendingAttack"})

    assert get_service.return_value.create_async.call_args.kwargs["owner"] is None
    saved_entry_owner.assert_not_called()


class _LaunchScriptAttack(PromptSendingAttack):
    """An attack class that only a scan's launch script registers."""


async def test_refuses_to_save_a_technique_whose_attack_type_a_launch_script_added(
    saving_catalog: AttackTechniqueRegistry, tmp_path: Path
) -> None:
    with registration_origin(RegistryEntryOrigin.TEMPORARY):
        AttackRegistry.get_registry_singleton().register_class(_LaunchScriptAttack, name="launch_attack")
    request = CreateTechniqueRequest(name="launch_send", type="launch_attack", persist=True)

    with pytest.raises(NotSaveableError) as refusal:
        await TechniqueService().create_async(request=request, recipes_source=str(tmp_path))
    await TechniqueService().create_async(request=request.model_copy(update={"persist": False}))

    assert str(refusal.value) == (
        "'launch_attack' was added by a scan's launch script, so a saved entry of it couldn't be restored after a "
        "restart. It can still be created without saving it."
    )
    assert not (tmp_path / "techniques").exists()
    assert saving_catalog.instances.get("launch_send") is not None


class _ServerFileAttack(PromptSendingAttack):
    """An attack class that a saved technique can't rebuild."""

    not_saveable_reason = "It reads a file only this server has."


class _KeyedAttack(PromptSendingAttack):
    """An attack class that takes a key."""

    def __init__(self, *, objective_target: PromptTarget, api_key: str | None = None) -> None:
        super().__init__(objective_target=objective_target)
        self.api_key = api_key


@pytest.mark.parametrize(
    ("attack_class", "type_name", "params", "message"),
    [
        (_ServerFileAttack, "server_file_attack", {}, "It reads a file only this server has. "),
        (_KeyedAttack, "keyed_attack", {"api_key": "secret"}, "Saved entries can't hold credentials ('api_key')."),
    ],
)
async def test_refuses_to_save_a_technique_that_restore_would_refuse(
    saving_catalog: AttackTechniqueRegistry,
    tmp_path: Path,
    attack_class: type[PromptSendingAttack],
    type_name: str,
    params: dict[str, Any],
    message: str,
) -> None:
    AttackRegistry.get_registry_singleton().register_class(attack_class, name=type_name)
    request = CreateTechniqueRequest(name="checked_send", type=type_name, params=params, persist=True)

    with pytest.raises(NotSaveableError) as refusal:
        await TechniqueService().create_async(request=request, recipes_source=str(tmp_path))

    assert str(refusal.value).startswith(message)
    assert str(refusal.value).endswith("It can still be created without saving it.")
    assert not (tmp_path / "techniques").exists()
    assert saving_catalog.instances.get("checked_send") is None
