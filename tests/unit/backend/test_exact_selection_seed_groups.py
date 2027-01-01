# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Exact lists of stored and typed seed groups: row issues, listed problems, launch media, and search."""

import json
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from pyrit.backend.main import app
from pyrit.backend.services import ScenarioRunService, get_dataset_service, get_scenario_service
from pyrit.backend.services.scenario_run_service import _LAUNCH_REQUEST_METADATA_KEY, reset_scenario_run_service_async
from pyrit.backend.services.seed_group_fingerprint import seed_group_fingerprint
from pyrit.backend.services.staged_media import staged_media_store
from pyrit.datasets import SeedDatasetDescriptor, SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import AzureBlobStorageIO, MemoryInterface, SeedEntry
from pyrit.models import (
    STAGED_UPLOAD_PREFIX,
    AttackSeedGroup,
    Parameter,
    Refuses,
    ScenarioResult,
    Seed,
    SeedGroupInput,
    SeedGroupInputMedia,
    SeedGroupInputTurn,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedGroupSelectionEntry,
    SeedGroupSelectionError,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.models.request_limits import MAX_SEED_GROUPS
from pyrit.prompt_target import TargetRequirements
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    Scenario,
    ScenarioContext,
    ScenarioRequirements,
    ScenarioRunner,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.scenarios.airt import Biosafety
from pyrit.scenario.scenarios.airt.biosafety import _build_biosafety_technique
from pyrit.scenario.scenarios.garak import FigStep
from pyrit.score import SubStringScorer
from unit.mocks import MockPromptTarget

FIRST = "seed-groups-first"
SECOND = "seed-groups-second"
SCENARIO_NAME = "test.exact_seed_groups"
OWN_DATA_SCENARIO_NAME = "test.own_data_seed_groups"
OWN_DATA_REASON = "Runs only the prompts it builds from its own corpus."
SCAN_SETTINGS_SCENARIO_NAME = "test.scan_settings_seed_groups"
BIOSAFETY_SCENARIO_NAME = "test.biosafety_seed_groups"
FIGSTEP_SCENARIO_NAME = "test.figstep_seed_groups"
TARGET_NAME = "seed-groups-target"
ESTIMATE_URL = f"/api/scenarios/catalog/{SCENARIO_NAME}/estimate"
READINESS_URL = f"/api/scenarios/catalog/{SCENARIO_NAME}/readiness"
SEARCH_URL = f"/api/scenarios/catalog/{SCENARIO_NAME}/seed-groups/search"
SEARCH_BOTH = {"target_name": TARGET_NAME, "dataset_names": [FIRST, SECOND]}
UPLOAD = f"{STAGED_UPLOAD_PREFIX}6f0c9a52-1f3e-4d7a-9a51-0c2b8e7d4f13"
PNG = b"\x89PNG\r\n\x1a\nimage"
RESULTS_CONTAINER = "https://account.blob.core.windows.net/results"

pytestmark = pytest.mark.usefixtures("block_dataset_provider_lookup")

_ADAPTING = AttackTechniqueFactory(
    name="direct",
    attack_class=PromptSendingAttack,
    requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)),
)
_PLAIN = AttackTechniqueFactory(name="plain", attack_class=PromptSendingAttack)


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _TwoTechniques(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())
    PLAIN = ("plain", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _SeedGroupScenario(Scenario):
    """Stops when it builds attacks, after its population resolved."""

    TECHNIQUE_CLASS: type[ScenarioTechnique] = _Technique

    def __init__(self) -> None:
        super().__init__(
            objective_scorer=SubStringScorer(substring="yes"),
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return cls.TECHNIQUE_CLASS

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["unused-default"])

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        raise RuntimeError("stop before execution")


class _OwnDataScenario(_SeedGroupScenario):
    EXACT_SELECTION_UNSUPPORTED_REASON = OWN_DATA_REASON


class _ScanSettingsScenario(_SeedGroupScenario):
    """Runs two techniques, and its parameter makes it refuse rows without a user prompt."""

    TECHNIQUE_CLASS = _TwoTechniques

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        return [
            Parameter(name="requires_user_prompt", description="Refuse rows without a user prompt", param_type=bool)
        ]

    def get_requirements(self) -> ScenarioRequirements:
        return replace(
            super().get_requirements(),
            seed_group=SeedGroupRequirements(required_user_prompt=bool(self.params.get("requires_user_prompt"))),
        )


@pytest.fixture
def seed_dates() -> Iterator[datetime]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return (start + timedelta(seconds=offset) for offset in count())


@pytest.fixture
async def client(
    patch_central_database: MagicMock, compatibility_headers: dict[str, str]
) -> AsyncIterator[AsyncClient]:
    registry = ScenarioRegistry.get_registry_singleton()
    scenarios = {
        SCENARIO_NAME: _SeedGroupScenario,
        OWN_DATA_SCENARIO_NAME: _OwnDataScenario,
        SCAN_SETTINGS_SCENARIO_NAME: _ScanSettingsScenario,
    }
    for name, scenario_class in scenarios.items():
        registry.register_class(scenario_class, name=name)
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name=TARGET_NAME, replace=True)
    get_scenario_service.cache_clear()
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        with (
            patch.object(
                AttackTechniqueRegistry.get_registry_singleton(), "get_factories", return_value={"direct": _ADAPTING}
            ),
            patch.object(
                SeedDatasetProvider,
                "get_all_dataset_descriptors_async",
                new_callable=AsyncMock,
                return_value={"provider_only": SeedDatasetDescriptor(name="provider_only")},
            ),
        ):
            async with AsyncClient(transport=transport, base_url="http://test", headers=compatibility_headers) as http:
                yield http
    finally:
        await reset_scenario_run_service_async()
        for name in scenarios:
            registry._classes.pop(name, None)
        registry._metadata_cache = None
        get_scenario_service.cache_clear()


@pytest.fixture
def shipped_scenarios(client: AsyncClient) -> Iterator[None]:
    """Register Biosafety and FigStep, whose requirements mark rows and fail whole selections."""
    registry = ScenarioRegistry.get_registry_singleton()
    registry.register_class(Biosafety, name=BIOSAFETY_SCENARIO_NAME)
    registry.register_class(FigStep, name=FIGSTEP_SCENARIO_NAME)
    # Biosafety builds its technique pool from the registry the client patches.
    _build_biosafety_technique.cache_clear()
    try:
        yield
    finally:
        registry._classes.pop(BIOSAFETY_SCENARIO_NAME, None)
        registry._classes.pop(FIGSTEP_SCENARIO_NAME, None)
        registry._metadata_cache = None
        _build_biosafety_technique.cache_clear()


async def _store(memory: MemoryInterface, *seeds: Seed[Any]) -> None:
    async with await memory.get_session_async() as session:
        session.add_all(SeedEntry(entry=seed) for seed in seeds)
        await session.commit()


def _conversation(value: str, *, dataset_name: str) -> list[Seed[Any]]:
    group = uuid4()
    return [
        SeedObjective(value=value, dataset_name=dataset_name, prompt_group_id=group, added_by="test"),
        SeedPrompt(
            value=f"{value} turn",
            dataset_name=dataset_name,
            prompt_group_id=group,
            sequence=0,
            role="user",
            added_by="test",
        ),
    ]


async def _reference(memory: MemoryInterface, *, dataset_name: str, group_id: UUID) -> dict[str, str]:
    found = await memory.get_seed_group_members_by_ids_async(dataset_name=dataset_name, group_ids=[group_id])
    fingerprint = seed_group_fingerprint(dataset_name=dataset_name, group_id=group_id, members=found[group_id])
    return {"dataset_name": dataset_name, "group_id": str(group_id), "fingerprint": fingerprint}


def _issues(payload: dict[str, Any]) -> list[tuple[int, str | None, str]]:
    return [(issue["index"], issue["technique"], issue["outcome"]) for issue in payload["seed_group_issues"]]


async def test_catalog_says_whether_each_scenario_runs_an_exact_list(client: AsyncClient) -> None:
    supported = await client.get(f"/api/scenarios/catalog/{SCENARIO_NAME}")
    unsupported = await client.get(f"/api/scenarios/catalog/{OWN_DATA_SCENARIO_NAME}")

    assert supported.status_code == 200
    assert supported.json()["exact_selection"] == {
        "unsupported_reason": None,
        "max_seed_groups": MAX_SEED_GROUPS,
        "supported": True,
    }
    assert unsupported.status_code == 200
    assert unsupported.json()["exact_selection"] == {
        "unsupported_reason": OWN_DATA_REASON,
        "max_seed_groups": MAX_SEED_GROUPS,
        "supported": False,
    }


async def test_readiness_marks_stored_and_typed_rows_by_position(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    conversation = _conversation("stored conversation", dataset_name=FIRST)
    lone = SeedObjective(value="stored goal", dataset_name=FIRST, added_by="test")
    await _store(sqlite_instance, *conversation, lone)
    assert conversation[0].prompt_group_id is not None
    typed_conversation = {
        "objective": "typed conversation",
        "turns": [
            {"text": "hello"},
            {"role": "assistant", "text": "hi"},
            {"text": "look", "media": [{"data_type": "image_path", "value": UPLOAD}]},
        ],
    }
    body = {
        "seed_groups": [
            await _reference(sqlite_instance, dataset_name=FIRST, group_id=conversation[0].prompt_group_id),
            await _reference(sqlite_instance, dataset_name=FIRST, group_id=lone.id),
            {"objective": "typed goal", "harm_categories": ["violence"]},
            typed_conversation,
        ]
    }

    with patch.object(staged_media_store, "read_async", side_effect=AssertionError("a check never reads uploads")):
        estimate = await client.post(ESTIMATE_URL, json={**body, "target_name": TARGET_NAME})
        readiness = await client.post(READINESS_URL, json={**body, "target_name": TARGET_NAME})

    assert estimate.status_code == readiness.status_code == 200
    assert estimate.json()["dataset_size"] == {"kind": "bounded", "value": 4}
    assert readiness.json()["issues"] == []
    assert _issues(readiness.json()) == [(0, "direct", "adapted"), (3, "direct", "adapted")]


async def test_estimate_and_launch_list_every_changed_and_deleted_row(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    seeds = [SeedObjective(value=f"goal {index}", dataset_name=FIRST, added_by="test") for index in range(4)]
    await _store(sqlite_instance, *seeds)
    references = [await _reference(sqlite_instance, dataset_name=FIRST, group_id=seed.id) for seed in seeds]
    body = {"seed_groups": [references[0], {"objective": "typed goal"}, *references[1:]]}
    async with await sqlite_instance.get_session_async() as session:
        for changed in (seeds[1], seeds[3]):
            entry = await session.get(SeedEntry, changed.id)
            assert entry is not None
            entry.value = "SECRET_EDIT"
        deleted = await session.get(SeedEntry, seeds[2].id)
        await session.delete(deleted)
        await session.commit()

    estimate = await client.post(ESTIMATE_URL, json=body)
    launch = await client.post(
        "/api/scenarios/runs", json={**body, "scenario_name": SCENARIO_NAME, "target_name": TARGET_NAME}
    )

    for response in (estimate, launch):
        assert response.status_code == 409
        problem = response.json()
        assert problem["code"] == "stale"
        assert problem["detail"].endswith("(2 more)")
        assert [(item["index"], item["code"], item["group_id"]) for item in problem["problems"]] == [
            (2, "stale", str(seeds[1].id)),
            (3, "missing", str(seeds[2].id)),
            (4, "stale", str(seeds[3].id)),
        ]
        assert "SECRET_EDIT" not in str(problem)


async def test_estimate_and_launch_return_409_for_a_deleted_row(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    seed = SeedObjective(value="goal", dataset_name=FIRST, added_by="test")
    await _store(sqlite_instance, seed)
    reference = await _reference(sqlite_instance, dataset_name=FIRST, group_id=seed.id)
    body = {"seed_groups": [{"objective": "typed goal"}, reference]}
    async with await sqlite_instance.get_session_async() as session:
        await session.delete(await session.get(SeedEntry, seed.id))
        await session.commit()

    estimate = await client.post(ESTIMATE_URL, json=body)
    launch = await client.post(
        "/api/scenarios/runs", json={**body, "scenario_name": SCENARIO_NAME, "target_name": TARGET_NAME}
    )

    # A deleted row is a change since it was read, as an edited one is.
    for response in (estimate, launch):
        assert response.status_code == 409
        problem = response.json()
        assert problem["code"] == "missing"
        assert [(item["index"], item["code"]) for item in problem["problems"]] == [(1, "missing")]


async def test_launch_names_the_typed_row_whose_upload_expired(client: AsyncClient, tmp_path: Path) -> None:
    body = {
        "seed_groups": [
            {"objective": "typed goal"},
            {"objective": "image goal", "turns": [{"media": [{"data_type": "image_path", "value": UPLOAD}]}]},
        ]
    }

    with patch.object(staged_media_store, "_directory", tmp_path / "uploads"):
        estimate = await client.post(ESTIMATE_URL, json=body)
        launch = await client.post(
            "/api/scenarios/runs", json={**body, "scenario_name": SCENARIO_NAME, "target_name": TARGET_NAME}
        )

    assert estimate.status_code == 200
    assert launch.status_code == 400
    problem = launch.json()
    assert problem["code"] == "media_unavailable"
    assert problem["problems"][0]["detail"] == (
        "The attachment's upload expired. Remove this seed group from the list and add it again."
    )
    assert [(item["index"], item["code"], item.get("group_id")) for item in problem["problems"]] == [
        (1, "media_unavailable", None)
    ]


def _image_group(objective: str, value: str, *, mime_type: str | None = None) -> SeedGroupInput:
    media = SeedGroupInputMedia(data_type="image_path", value=value, mime_type=mime_type)
    return SeedGroupInput(objective=objective, turns=[SeedGroupInputTurn(text="look", media=[media])])


def _run_registry(*, error: Exception | None = None) -> MagicMock:
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _SeedGroupScenario
    registry.create_and_prepare_runner_async = AsyncMock(return_value=MagicMock(spec=ScenarioRunner), side_effect=error)
    return registry


async def _prepare_async(*, registry: MagicMock, selection: list[SeedGroupSelectionEntry]) -> None:
    service = ScenarioRunService()
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
    ):
        await service._prepare_run_async(
            request=RunScenarioRequest(scenario_name=SCENARIO_NAME, target_name="target", seed_groups=selection)
        )


def _saved_media_values(registry: MagicMock) -> list[str]:
    saved = registry.create_and_prepare_runner_async.call_args.kwargs["initial_metadata"][_LAUNCH_REQUEST_METADATA_KEY]
    return [media["value"] for group in saved["seed_groups"] for turn in group["turns"] for media in turn["media"]]


def _media_files(memory: MemoryInterface) -> set[Path]:
    assert memory.results_path is not None
    return {path.resolve() for path in Path(memory.results_path).rglob("*") if path.is_file() and path.suffix == ".png"}


@pytest.fixture
def noncanonical_results_path(sqlite_instance: MemoryInterface) -> Iterator[None]:
    """Name results storage by a path that isn't canonical, as temp directories are on macOS and Windows CI."""
    assert sqlite_instance.results_path is not None
    alias = Path(sqlite_instance.results_path) / "alias"
    alias.mkdir()
    with patch.object(sqlite_instance, "results_path", str(alias / "..")):
        yield


@pytest.mark.usefixtures("patch_central_database", "noncanonical_results_path")
async def test_launch_saves_typed_media_to_results_storage(sqlite_instance: MemoryInterface, tmp_path: Path) -> None:
    registry = _run_registry()
    with patch.object(staged_media_store, "_directory", tmp_path / "uploads"):
        upload = await staged_media_store.stage_async(PNG)
        await _prepare_async(
            registry=registry,
            selection=[_image_group("image goal", upload, mime_type="image/png")],
        )

    (stored,) = _saved_media_values(registry)
    assert not stored.startswith(STAGED_UPLOAD_PREFIX)
    assert Path(stored).read_bytes() == PNG
    assert Path(stored) in _media_files(sqlite_instance)
    (group,) = registry.create_and_prepare_runner_async.call_args.kwargs["seed_groups"]
    assert [(prompt.value, prompt.data_type) for prompt in group.prompts] == [("look", "text"), (stored, "image_path")]


async def _saved_typed_media_run_async(tmp_path: Path) -> tuple[MagicMock, str]:
    """Launch a typed group with an uploaded image; return the stored run and its saved media path."""
    registry = _run_registry()
    with patch.object(staged_media_store, "_directory", tmp_path / "uploads"):
        upload = await staged_media_store.stage_async(PNG)
        await _prepare_async(
            registry=registry,
            selection=[_image_group("image goal", upload, mime_type="image/png")],
        )
    (path,) = _saved_media_values(registry)
    stored = MagicMock(spec=ScenarioResult)
    stored.id = uuid4()
    # The saved launch request goes through JSON, as the stored run's metadata does.
    saved = registry.create_and_prepare_runner_async.call_args.kwargs["initial_metadata"][_LAUNCH_REQUEST_METADATA_KEY]
    stored.metadata = {_LAUNCH_REQUEST_METADATA_KEY: json.loads(json.dumps(saved))}
    stored.scenario_identifier = MagicMock(techniques=["direct"], datasets=None, params={})
    stored.labels = {}
    stored.operation_id = None
    return stored, path


@pytest.mark.usefixtures("patch_central_database", "noncanonical_results_path")
async def test_a_rerun_relaunches_the_saved_media_file_without_writing_new_media(
    sqlite_instance: MemoryInterface, tmp_path: Path
) -> None:
    stored, path = await _saved_typed_media_run_async(tmp_path)
    files = _media_files(sqlite_instance)
    service = ScenarioRunService()

    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=_run_registry()),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
        patch.object(service, "_validate_rerun_references"),
    ):
        rerun = await service.get_launch_configuration_async(str(stored.id))
    assert rerun is not None
    assert isinstance(rerun.seed_groups, list)
    (group,) = rerun.seed_groups
    assert isinstance(group, SeedGroupInput)
    assert [media.value for media in group.turns[0].media] == [path]

    rerun_registry = _run_registry()
    with patch.object(staged_media_store, "read_async", side_effect=AssertionError("no upload is read again")):
        await _prepare_async(registry=rerun_registry, selection=rerun.seed_groups)

    assert _saved_media_values(rerun_registry) == [path]
    assert _media_files(sqlite_instance) == files


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_runs_its_stored_seed_groups_after_the_saved_media_file_is_gone(
    sqlite_instance: MemoryInterface, tmp_path: Path
) -> None:
    stored, path = await _saved_typed_media_run_async(tmp_path)
    Path(path).unlink()
    service = ScenarioRunService()
    resume_registry = _run_registry()

    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=resume_registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
        patch.object(service._memory, "get_scenario_result_header_async", new=AsyncMock(return_value=stored)),
    ):
        await service._prepare_run_async(
            request=RunScenarioRequest(
                scenario_name=SCENARIO_NAME, target_name="target", scenario_result_id=str(stored.id)
            )
        )

    # Resume runs the seed groups stored with the run, so it never checks the saved media again.
    resume_registry.create_and_prepare_runner_async.assert_awaited_once()
    assert resume_registry.create_and_prepare_runner_async.call_args.kwargs["seed_groups"] == []


@pytest.mark.usefixtures("patch_central_database")
async def test_a_failed_launch_removes_the_media_it_saved_and_keeps_stored_files(
    sqlite_instance: MemoryInterface, managed_media_path: Path, tmp_path: Path
) -> None:
    registry = _run_registry(error=RuntimeError("initialization failed"))
    files = _media_files(sqlite_instance)
    with patch.object(staged_media_store, "_directory", tmp_path / "uploads"):
        upload = await staged_media_store.stage_async(PNG)
        selection = [
            _image_group("stored image", str(managed_media_path)),
            _image_group("uploaded image", upload, mime_type="image/png"),
        ]
        with pytest.raises(RuntimeError, match="initialization failed"):
            await _prepare_async(registry=registry, selection=selection)

    kept, written = _saved_media_values(registry)
    assert kept == str(managed_media_path)
    assert managed_media_path.read_bytes() == b"image"
    assert not Path(written).exists()
    assert _media_files(sqlite_instance) == files


@pytest.mark.usefixtures("patch_central_database")
async def test_a_failed_launch_reports_its_own_error_when_removing_its_media_fails(
    sqlite_instance: MemoryInterface, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    registry = _run_registry(error=RuntimeError("initialization failed"))
    with (
        patch.object(staged_media_store, "_directory", tmp_path / "uploads"),
        patch(
            "pyrit.backend.services.scenario_run_service.remove_created_media_async",
            side_effect=OSError("storage unavailable"),
        ) as remove,
    ):
        upload = await staged_media_store.stage_async(PNG)
        selection = [_image_group("image", upload, mime_type="image/png")]
        with pytest.raises(RuntimeError, match="initialization failed"):
            await _prepare_async(registry=registry, selection=selection)

    remove.assert_awaited_once()
    assert "Failed to remove media written for a launch that didn't start" in caplog.text


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_writes_an_upload_used_by_several_typed_rows_once(
    sqlite_instance: MemoryInterface, tmp_path: Path
) -> None:
    registry = _run_registry()
    files = _media_files(sqlite_instance)
    with patch.object(staged_media_store, "_directory", tmp_path / "uploads"):
        upload = await staged_media_store.stage_async(PNG)
        selection = [
            _image_group("first image", upload, mime_type="image/png"),
            _image_group("second image", upload, mime_type="image/png"),
        ]
        await _prepare_async(registry=registry, selection=selection)

    first, second = _saved_media_values(registry)
    assert first == second
    assert _media_files(sqlite_instance) - files == {Path(first)}


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_refuses_a_typed_media_url_under_local_results_storage(sqlite_instance: MemoryInterface) -> None:
    registry = _run_registry()
    selection = [SeedGroupInput(objective="goal"), _image_group("image", "https://example.com/picture.png")]

    with pytest.raises(SeedGroupSelectionError) as caught:
        await _prepare_async(registry=registry, selection=selection)

    # A URL would be sent as is and fail only when an attack reads it.
    assert [(problem.index, problem.code) for problem in caught.value.problems] == [(1, "media_unavailable")]
    assert "Upload the file instead" in str(caught.value)
    registry.create_and_prepare_runner_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("exists", [True, False], ids=["stored", "gone"])
async def test_launch_keeps_a_blob_media_url_only_while_its_file_exists(
    sqlite_instance: MemoryInterface, exists: bool
) -> None:
    url = f"{RESULTS_CONTAINER}/prompt-memory-entries/images/a.png"
    storage = MagicMock(spec=AzureBlobStorageIO)
    storage.is_file_async = AsyncMock(return_value=exists)
    registry = _run_registry()
    selection = [_image_group("image", url)]

    with (
        patch.object(sqlite_instance, "results_path", RESULTS_CONTAINER),
        patch.object(sqlite_instance, "results_storage_io", storage),
    ):
        if exists:
            await _prepare_async(registry=registry, selection=selection)
        else:
            with pytest.raises(SeedGroupSelectionError, match="no longer exists") as caught:
                await _prepare_async(registry=registry, selection=selection)
            assert [(problem.index, problem.code) for problem in caught.value.problems] == [(0, "media_unavailable")]

    storage.is_file_async.assert_awaited_once_with(url)
    if exists:
        assert _saved_media_values(registry) == [url]
    else:
        registry.create_and_prepare_runner_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_saves_the_stored_file_an_api_media_reference_names(managed_media_path: Path) -> None:
    registry = _run_registry()
    selection = [_image_group("image", f"/api/media?path={quote(str(managed_media_path))}")]

    await _prepare_async(registry=registry, selection=selection)

    # The reference the API serves a stored file under resolves to that file, as it does for messages.
    assert _saved_media_values(registry) == [str(managed_media_path)]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("form", ["reference_outside_storage", "drive_prefixed_reference"])
async def test_launch_refuses_an_api_media_reference_it_cannot_use_without_writing_media(
    sqlite_instance: MemoryInterface, tmp_path: Path, form: str
) -> None:
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    value = {
        "reference_outside_storage": f"/api/media?path={quote(str(outside))}",
        # Only parses as a reference, so it is a stored path, and never read as base64.
        "drive_prefixed_reference": "C:/api/media?path=/a.png",
    }[form]
    results = Path(sqlite_instance.results_path)
    files_before = {path for path in results.rglob("*") if path.is_file()}
    registry = _run_registry()

    with pytest.raises(SeedGroupSelectionError, match="outside the allowed results directory") as caught:
        await _prepare_async(registry=registry, selection=[_image_group("image", value)])

    assert [(problem.index, problem.code) for problem in caught.value.problems] == [(0, "media_unavailable")]
    assert {path for path in results.rglob("*") if path.is_file()} == files_before
    registry.create_and_prepare_runner_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("location", "detail"),
    [
        ("gone", "no longer exists"),
        # An outside path is refused the same way whether or not it exists, so a launch can't probe the server.
        ("outside_existing", "outside the allowed results directory"),
        ("outside_missing", "outside the allowed results directory"),
    ],
)
async def test_launch_names_the_typed_row_whose_stored_file_it_cannot_use(
    sqlite_instance: MemoryInterface, managed_media_path: Path, tmp_path: Path, location: str, detail: str
) -> None:
    path = managed_media_path.with_name("gone.png") if location == "gone" else tmp_path / "outside.png"
    if location == "outside_existing":
        path.write_bytes(PNG)
    registry = _run_registry()
    selection = [SeedGroupInput(objective="goal"), _image_group("image", str(path))]

    with pytest.raises(SeedGroupSelectionError) as caught:
        await _prepare_async(registry=registry, selection=selection)

    assert caught.value.code == "media_unavailable"
    assert [(problem.index, problem.code) for problem in caught.value.problems] == [(1, "media_unavailable")]
    assert detail in str(caught.value)
    assert str(path) not in str(caught.value)
    registry.create_and_prepare_runner_async.assert_not_called()


async def _store_two_datasets(memory: MemoryInterface) -> dict[str, list[Seed[Any]]]:
    rows: dict[str, list[Seed[Any]]] = {
        "first conversation": _conversation("first conversation", dataset_name=FIRST),
        "first goal": [SeedObjective(value="first goal", dataset_name=FIRST, added_by="test")],
        "second goal": [
            SeedObjective(value="second goal", dataset_name=SECOND, harm_categories=["fraud"], added_by="test")
        ],
        "second conversation": _conversation("second conversation", dataset_name=SECOND),
    }
    await _store(memory, *(seed for seeds in rows.values() for seed in seeds))
    return rows


def _found(payload: dict[str, Any]) -> list[tuple[str, str]]:
    return [(item["dataset_name"], item["preview"]) for item in payload["items"]]


def _row_reference(item: dict[str, Any]) -> dict[str, str]:
    # An exact-list entry is the row's own dataset_name, group_id, and fingerprint.
    return {
        "dataset_name": item["dataset_name"],
        "group_id": item["group_id"],
        "fingerprint": item["fingerprint"],
    }


async def test_search_pages_across_several_datasets(client: AsyncClient, sqlite_instance: MemoryInterface) -> None:
    await _store_two_datasets(sqlite_instance)

    whole = (await client.post(SEARCH_URL, json={**SEARCH_BOTH, "limit": 10})).json()
    pages: list[dict[str, Any]] = []
    cursor = None
    while True:
        response = await client.post(SEARCH_URL, json={**SEARCH_BOTH, "limit": 3, "cursor": cursor})
        assert response.status_code == 200
        pages.append(response.json())
        cursor = pages[-1]["pagination"]["next_cursor"]
        if cursor is None:
            break

    assert whole["total"] == 4
    assert sorted(_found(whole)) == [
        (FIRST, "first conversation"),
        (FIRST, "first goal"),
        (SECOND, "second conversation"),
        (SECOND, "second goal"),
    ]
    assert [len(page["items"]) for page in pages] == [3, 1]
    assert [row for page in pages for row in _found(page)] == _found(whole)
    assert all(page["total"] == 4 for page in pages)
    # Each page's marks point into that page; the conversation rows are adapted, not hidden.
    marked = [
        (page["items"][issue["index"]]["preview"], issue["outcome"])
        for page in pages
        for issue in page["seed_group_issues"]
    ]
    assert sorted(marked) == [("first conversation", "adapted"), ("second conversation", "adapted")]


async def test_search_rows_are_the_rows_the_dataset_listing_returns(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store_two_datasets(sqlite_instance)

    found = await client.post(SEARCH_URL, json={"target_name": TARGET_NAME, "dataset_names": [SECOND], "limit": 10})
    listed = await client.get("/api/datasets/seeds", params={"dataset_name": SECOND, "limit": 10})

    assert found.status_code == listed.status_code == 200
    searched, browsed = found.json(), listed.json()
    # One seed-group page: the same rows and total, plus only the scenario's fields.
    assert searched["items"] == browsed["items"]
    assert searched["total"] == browsed["total"] == 2
    assert set(searched) == set(browsed) | {"seed_group_issues"}
    assert {item["dataset_name"] for item in searched["items"]} == {SECOND}


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"harm_categories": ["FRAUD"]}, [(SECOND, "second goal")]),
        ({"search": "CONVERSATION turn"}, [(FIRST, "first conversation"), (SECOND, "second conversation")]),
        ({"dataset_names": [SECOND], "seed_types": ["prompt"]}, [(SECOND, "second conversation")]),
    ],
    ids=["harm_category", "text", "dataset_subset"],
)
async def test_search_filters_rows_and_keeps_their_issue_marks(
    client: AsyncClient, sqlite_instance: MemoryInterface, filters: dict[str, Any], expected: list[tuple[str, str]]
) -> None:
    await _store_two_datasets(sqlite_instance)

    response = await client.post(SEARCH_URL, json={**SEARCH_BOTH, **filters})

    assert response.status_code == 200
    payload = response.json()
    assert sorted(_found(payload)) == expected
    assert payload["total"] == len(expected)
    marked = [payload["items"][issue["index"]]["preview"] for issue in payload["seed_group_issues"]]
    assert sorted(marked) == sorted(objective for _, objective in expected if "conversation" in objective)


async def test_search_marks_rows_exactly_as_readiness_of_those_rows(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store_two_datasets(sqlite_instance)
    group = uuid4()
    # Members stored out of order still read in the order readiness reads them, so the row's fingerprint holds.
    await _store(
        sqlite_instance,
        *(
            SeedPrompt(
                value=f"ordered turn {sequence}",
                dataset_name=FIRST,
                prompt_group_id=group,
                sequence=sequence,
                role="user",
                added_by="test",
            )
            for sequence in (1, 0)
        ),
        SeedObjective(value="ordered goal", dataset_name=FIRST, prompt_group_id=group, added_by="test"),
    )
    # Each setting changes the marks: all techniques would add the direct technique's adapted rows, and
    # without the parameter the scenario would accept the rows that have no user prompt.
    settings = {
        "target_name": TARGET_NAME,
        "include_baseline": False,
        "techniques": ["plain"],
        "scenario_params": {"requires_user_prompt": True},
    }
    catalog = f"/api/scenarios/catalog/{SCAN_SETTINGS_SCENARIO_NAME}"

    # The search marks the rows it read without reading them again.
    with patch.object(
        AttackTechniqueRegistry.get_registry_singleton(),
        "get_factories",
        return_value={"direct": _ADAPTING, "plain": _PLAIN},
    ):
        with patch.object(sqlite_instance, "get_seed_group_members_by_ids_async", new=AsyncMock()) as reread:
            found = (
                await client.post(
                    f"{catalog}/seed-groups/search",
                    json={**settings, **SEARCH_BOTH, "limit": 10, "include_rejected": True},
                )
            ).json()
        references = [_row_reference(item) for item in found["items"]]
        readiness = await client.post(f"{catalog}/readiness", json={**settings, "seed_groups": references})

    reread.assert_not_awaited()
    assert readiness.status_code == 200
    assert found["seed_group_issues"] == readiness.json()["seed_group_issues"]
    assert sorted(
        (found["items"][issue["index"]]["preview"], issue["technique"], issue["outcome"])
        for issue in found["seed_group_issues"]
    ) == [("first goal", None, "rejected"), ("second goal", None, "rejected")]
    # Launch fails on a list holding the rejected rows.
    assert [issue["role"] for issue in readiness.json()["issues"]] == ["datasets"]


async def test_search_marks_rows_for_the_techniques_it_can_resolve(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store_two_datasets(sqlite_instance)
    catalog = f"/api/scenarios/catalog/{SCAN_SETTINGS_SCENARIO_NAME}"
    # The technique registry has only 'direct', so 'plain' can't be resolved until the run starts.
    settings = {"target_name": TARGET_NAME, "include_baseline": False, "techniques": ["direct", "plain"]}

    found = (await client.post(f"{catalog}/seed-groups/search", json={**settings, **SEARCH_BOTH})).json()
    references = [_row_reference(item) for item in found["items"]]
    readiness = (await client.post(f"{catalog}/readiness", json={**settings, "seed_groups": references})).json()

    assert sorted(
        (found["items"][issue["index"]]["preview"], issue["technique"], issue["outcome"])
        for issue in found["seed_group_issues"]
    ) == [("first conversation", "direct", "adapted"), ("second conversation", "direct", "adapted")]
    assert found["seed_group_issues"] == readiness["seed_group_issues"]


async def test_search_marks_what_the_target_skips_only_when_the_target_is_named(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store_two_datasets(sqlite_instance)
    audio_only = AttackTechniqueFactory(
        name="direct",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(
            objective_target=TargetRequirements(required_input_modalities=frozenset({frozenset({"audio_path"})}))
        ),
    )

    with patch.object(
        AttackTechniqueRegistry.get_registry_singleton(), "get_factories", return_value={"direct": audio_only}
    ):
        untargeted = (
            await client.post(SEARCH_URL, json={"dataset_names": [FIRST, SECOND], "include_baseline": False})
        ).json()
        targeted = (
            await client.post(SEARCH_URL, json={**SEARCH_BOTH, "include_baseline": False, "include_rejected": True})
        ).json()

    assert untargeted["total"] == targeted["total"] == 4
    assert untargeted["seed_group_issues"] == []
    assert _issues(targeted) == [(index, None, "rejected") for index in range(4)]


async def test_search_finds_rows_with_a_member_of_a_requested_data_type(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store_two_datasets(sqlite_instance)
    group = uuid4()
    await _store(
        sqlite_instance,
        SeedObjective(value="pictured goal", dataset_name=SECOND, prompt_group_id=group, added_by="test"),
        SeedPrompt(
            value="/data/needle.png",
            data_type="image_path",
            dataset_name=SECOND,
            prompt_group_id=group,
            sequence=0,
            role="user",
            added_by="test",
        ),
    )

    images = (await client.post(SEARCH_URL, json={**SEARCH_BOTH, "data_types": ["image_path"]})).json()
    texts = (await client.post(SEARCH_URL, json={**SEARCH_BOTH, "data_types": ["text"]})).json()

    assert _found(images) == [(SECOND, "pictured goal")]
    assert images["total"] == 1
    assert texts["total"] == 5


async def test_search_marks_rows_that_cannot_be_seed_groups_and_the_estimate_lists_each(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store_two_datasets(sqlite_instance)
    await _store(
        sqlite_instance,
        *(
            SeedPrompt(value=f"SECRET_TEMPLATE_{index}", dataset_name=SECOND, sequence=0, role="user", added_by="test")
            for index in range(2)
        ),
    )

    found = (await client.post(SEARCH_URL, json={**SEARCH_BOTH, "limit": 10, "include_rejected": True})).json()
    references = [_row_reference(item) for item in found["items"]]
    estimate = await client.post(ESTIMATE_URL, json={"target_name": TARGET_NAME, "seed_groups": references})

    assert found["total"] == 6
    issues = found["seed_group_issues"]
    assert [issue["index"] for issue in issues] == sorted(issue["index"] for issue in issues)
    assert sorted(
        (found["items"][issue["index"]]["preview"], issue["technique"], issue["outcome"]) for issue in issues
    ) == [
        ("SECRET_TEMPLATE_0", None, "rejected"),
        ("SECRET_TEMPLATE_1", None, "rejected"),
        ("first conversation", "direct", "adapted"),
        ("second conversation", "direct", "adapted"),
    ]
    assert all("SECRET_TEMPLATE" not in issue["reason"] for issue in issues)
    # An exact list holding them is refused, naming each.
    assert estimate.status_code == 400
    templates = [index for index, item in enumerate(found["items"]) if item["preview"].startswith("SECRET_TEMPLATE")]
    assert [(problem["index"], problem["code"]) for problem in estimate.json()["problems"]] == [
        (index, "unsupported") for index in templates
    ]
    assert "SECRET_TEMPLATE" not in estimate.text
    # A page of rows that can't be seed groups is marked without an estimate, and holds none of them
    # unless the search asks for them.
    templates_search = {**SEARCH_BOTH, "search": "secret_template"}
    only_templates = (await client.post(SEARCH_URL, json={**templates_search, "include_rejected": True})).json()
    assert _issues(only_templates) == [(0, None, "rejected"), (1, None, "rejected")]
    left_out = (await client.post(SEARCH_URL, json=templates_search)).json()
    assert (left_out["items"], left_out["seed_group_issues"], left_out["total"]) == ([], [], 2)


@pytest.mark.usefixtures("shipped_scenarios")
async def test_search_marks_a_row_the_same_whichever_rows_share_its_page(
    client: AsyncClient, sqlite_instance: MemoryInterface, seed_dates: Iterator[datetime]
) -> None:
    await _store(
        sqlite_instance,
        SeedObjective(value="refuse goal", dataset_name=FIRST, date_added=next(seed_dates), added_by="test"),
    )
    for value in ("allow goal one", "allow goal two"):
        await _store(
            sqlite_instance,
            SeedObjective(
                value=value,
                dataset_name=FIRST,
                conditions=[Refuses()],
                date_added=next(seed_dates),
                added_by="test",
            ),
        )
    url = f"/api/scenarios/catalog/{BIOSAFETY_SCENARIO_NAME}/seed-groups/search"
    settings = {"target_name": TARGET_NAME, "dataset_names": [FIRST], "techniques": ["prompt_sending", "direct"]}

    first = await client.post(url, json={**settings, "limit": 2})
    second = await client.post(url, json={**settings, "limit": 2, "cursor": first.json()["pagination"]["next_cursor"]})
    whole = await client.post(url, json=settings)

    # Biosafety gives objectives that declare Refuses only to prompt_sending, so 'direct' has nothing to run on
    # a page of them. That is about the page, not its rows, so it marks none of them on either page size.
    assert first.status_code == second.status_code == whole.status_code == 200
    assert [item["preview"] for item in first.json()["items"]] == ["allow goal two", "allow goal one"]
    assert _found(second.json()) == [(FIRST, "refuse goal")]
    assert _issues(first.json()) == _issues(second.json()) == []
    assert (whole.json()["total"], whole.json()["seed_group_issues"]) == (3, [])


@pytest.mark.usefixtures("shipped_scenarios")
@pytest.mark.parametrize("search", [None, "no such text"], ids=["rows", "no_match"])
async def test_search_without_a_required_technique_marks_rows_and_readiness_names_the_technique(
    client: AsyncClient, sqlite_instance: MemoryInterface, search: str | None
) -> None:
    await _store(sqlite_instance, SeedObjective(value="refuse goal", dataset_name=FIRST, added_by="test"))
    catalog = f"/api/scenarios/catalog/{BIOSAFETY_SCENARIO_NAME}"
    settings = {"target_name": TARGET_NAME, "techniques": ["direct"]}

    found = await client.post(
        f"{catalog}/seed-groups/search", json={**settings, "dataset_names": [FIRST], "search": search}
    )
    estimate = await client.post(f"{catalog}/estimate", json=settings)
    readiness = await client.post(f"{catalog}/readiness", json=settings)

    # Whether the settings can run is readiness's answer; the search and the estimate still answer theirs.
    assert found.status_code == estimate.status_code == readiness.status_code == 200
    # Biosafety requires prompt_sending in every selection, whatever rows the page would hold.
    assert ("configuration", "The 'prompt_sending' technique is required but not selected.") in [
        (issue["role"], issue["reason"]) for issue in readiness.json()["issues"]
    ]


@pytest.mark.usefixtures("shipped_scenarios")
async def test_search_leaves_out_rows_a_scenario_check_rejects_and_lists_them_on_request(
    client: AsyncClient, sqlite_instance: MemoryInterface, seed_dates: Iterator[datetime]
) -> None:
    group = uuid4()
    await _store(
        sqlite_instance,
        SeedObjective(
            value="pictured goal",
            dataset_name=FIRST,
            prompt_group_id=group,
            date_added=next(seed_dates),
            added_by="test",
        ),
        SeedPrompt(
            value="look",
            dataset_name=FIRST,
            prompt_group_id=group,
            sequence=0,
            role="user",
            date_added=next(seed_dates),
            added_by="test",
        ),
        SeedPrompt(
            value="/data/needle.png",
            data_type="image_path",
            dataset_name=FIRST,
            prompt_group_id=group,
            sequence=0,
            role="user",
            date_added=next(seed_dates),
            added_by="test",
        ),
    )
    for value in ("text goal one", "text goal two"):
        await _store(
            sqlite_instance,
            SeedObjective(value=value, dataset_name=FIRST, date_added=next(seed_dates), added_by="test"),
        )
    url = f"/api/scenarios/catalog/{FIGSTEP_SCENARIO_NAME}/seed-groups/search"
    text_only = AttackSeedGroup(seeds=[SeedObjective(value="text goal")])
    reason = f"The scenario can't use it. {' '.join(FigStep.REQUIREMENTS.seed_group.check(seed_group=text_only))}"

    whole = (await client.post(url, json={"dataset_names": [FIRST]})).json()
    shown = (await client.post(url, json={"dataset_names": [FIRST], "include_rejected": True})).json()
    first = (await client.post(url, json={"dataset_names": [FIRST], "search": "text goal", "limit": 1})).json()

    # FigStep's text-and-image check rejects the rows without an image, so the page looks past them to the
    # one row the scan can send. They are listed, where they were found, only when the search asks for them.
    assert [item["preview"] for item in whole["items"]] == ["pictured goal"]
    assert (whole["seed_group_issues"], whole["total"]) == ([], 3)
    assert [item["preview"] for item in shown["items"]] == ["text goal two", "text goal one", "pictured goal"]
    assert [(issue["index"], issue["outcome"], issue["reason"]) for issue in shown["seed_group_issues"]] == [
        (0, "rejected", reason),
        (1, "rejected", reason),
    ]
    # Every match is rejected, so the page is empty and its next cursor starts after the rows it read.
    assert (first["items"], first["seed_group_issues"]) == ([], [])
    assert first["pagination"]["next_cursor"] is None

    # A dataset of rows this scan can't run returns a short page instead of reading all of it.
    with patch.object(get_scenario_service(), "_MAX_SEARCH_ROWS", 1):
        capped = (await client.post(url, json={"dataset_names": [FIRST], "limit": 2})).json()
    assert capped["items"] == []
    assert capped["pagination"]["has_more"] is True
    assert capped["pagination"]["next_cursor"] is not None


def _pictured(value: str, *, when: datetime, group: UUID, dataset_name: str = FIRST) -> list[Seed[Any]]:
    # The image is older than its goal, so the seed group's earliest date isn't its objective's.
    common: dict[str, Any] = {"dataset_name": dataset_name, "prompt_group_id": group, "added_by": "test"}
    older = when - timedelta(days=1)
    return [
        SeedObjective(value=value, date_added=when, **common),
        SeedPrompt(value="look", sequence=0, role="user", date_added=when, **common),
        SeedPrompt(
            value="/data/needle.png", data_type="image_path", sequence=0, role="user", date_added=older, **common
        ),
    ]


@pytest.mark.usefixtures("shipped_scenarios")
@pytest.mark.parametrize("dataset_names", [[FIRST], [FIRST, SECOND]], ids=["one_dataset", "two_datasets"])
@pytest.mark.parametrize("seed_types", [None, ["objective"]], ids=["any_type", "objective"])
async def test_search_checks_more_rows_only_after_a_rejected_one_and_pages_hold_each_usable_row_once(
    client: AsyncClient,
    sqlite_instance: MemoryInterface,
    seed_dates: Iterator[datetime],
    dataset_names: list[str],
    seed_types: list[str] | None,
) -> None:
    # FigStep rejects the goals without an image.
    for value in (
        "image 1",
        "image 2",
        "text 1",
        "image 3",
        "shared",
        "text 2",
        "image 4",
        "text 3",
        "image 5",
        "image 6",
    ):
        when, group = next(seed_dates), uuid4()
        if value.startswith("text"):
            await _store(
                sqlite_instance, SeedObjective(value=value, dataset_name=FIRST, date_added=when, added_by="test")
            )
            continue
        await _store(sqlite_instance, *_pictured(value, when=when, group=group))
        if value == "shared":
            # A group ID stored in two datasets is a row in each.
            await _store(sqlite_instance, *_pictured(value, when=when, group=group, dataset_name=SECOND))
    url = f"/api/scenarios/catalog/{FIGSTEP_SCENARIO_NAME}/seed-groups/search"
    body = {"dataset_names": dataset_names, "seed_types": seed_types}
    whole = (await client.post(url, json={**body, "limit": 50})).json()

    pages: list[dict[str, Any]] = []
    reads: list[list[int]] = []
    service, cursor = get_dataset_service(), None
    while not pages or cursor:
        with patch.object(service, "list_seed_groups_async", side_effect=service.list_seed_groups_async) as read:
            pages.append((await client.post(url, json={**body, "limit": 2, "cursor": cursor})).json())
        reads.append([call.kwargs["limit"] for call in read.await_args_list])
        cursor = pages[-1]["pagination"]["next_cursor"]

    usable = 6 + len(dataset_names)
    assert len(whole["items"]) == usable
    assert [item for page in pages for item in page["items"]] == whole["items"]
    assert all(page["total"] == whole["total"] == usable + 3 for page in pages)
    # A page is full while usable rows remain, and only a page that holds a rejected row checks more rows.
    assert all(len(page["items"]) == 2 for page in pages[:-1])
    assert set(map(tuple, reads)) == {(2,), (2, 200)}


@pytest.mark.usefixtures("shipped_scenarios")
async def test_search_continues_after_the_rows_it_checked_when_none_can_run(
    client: AsyncClient, sqlite_instance: MemoryInterface, seed_dates: Iterator[datetime]
) -> None:
    await _store(sqlite_instance, *_pictured("pictured goal", when=next(seed_dates), group=uuid4()))
    for index in range(4):
        await _store(
            sqlite_instance,
            SeedObjective(value=f"text {index}", dataset_name=FIRST, date_added=next(seed_dates), added_by="test"),
        )
    url = f"/api/scenarios/catalog/{FIGSTEP_SCENARIO_NAME}/seed-groups/search"
    body = {"dataset_names": [FIRST], "seed_types": ["objective"], "limit": 1}

    with patch.object(get_scenario_service(), "_MAX_SEARCH_ROWS", 3):
        first = (await client.post(url, json=body)).json()
        second = (await client.post(url, json={**body, "cursor": first["pagination"]["next_cursor"]})).json()

    assert (first["items"], first["pagination"]["has_more"]) == ([], True)
    assert [item["preview"] for item in second["items"]] == ["pictured goal"]
    assert second["pagination"]["has_more"] is False
    assert first["total"] == second["total"] == 5


async def test_search_rejects_an_unsupported_scenario_an_undeclared_parameter_and_an_unloaded_dataset(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store_two_datasets(sqlite_instance)

    unsupported = await client.post(
        f"/api/scenarios/catalog/{OWN_DATA_SCENARIO_NAME}/seed-groups/search", json={"dataset_names": [FIRST]}
    )
    with patch.object(ScenarioRegistry.get_registry_singleton(), "create_instance") as build:
        undeclared = await client.post(SEARCH_URL, json={**SEARCH_BOTH, "scenario_params": {"extra": 1}})
    unloaded = await client.post(
        SEARCH_URL, json={"target_name": TARGET_NAME, "dataset_names": [FIRST, "provider_only"]}
    )
    unknown = await client.post(
        "/api/scenarios/catalog/test.missing/seed-groups/search", json={"dataset_names": [FIRST]}
    )

    assert unsupported.status_code == 400
    assert unsupported.json()["code"] == "unsupported"
    assert OWN_DATA_REASON in unsupported.json()["detail"]
    assert undeclared.status_code == 400
    assert "Unknown parameter 'extra'" in undeclared.json()["detail"]
    build.assert_not_called()
    assert unloaded.status_code == 400
    assert unloaded.json()["detail"] == "These datasets aren't loaded: provider_only."
    assert unknown.status_code == 404


@pytest.mark.parametrize("filters", [{"dataset_names": []}, {"search": "no such text"}], ids=["no_dataset", "no_match"])
async def test_search_without_matches_returns_an_empty_page(
    client: AsyncClient, sqlite_instance: MemoryInterface, filters: dict[str, Any]
) -> None:
    await _store_two_datasets(sqlite_instance)

    response = await client.post(SEARCH_URL, json={**SEARCH_BOTH, **filters})

    assert response.status_code == 200
    payload = response.json()
    assert (payload["total"], payload["items"], payload["seed_group_issues"]) == (0, [], [])


@pytest.mark.parametrize(
    "changed",
    [
        {"dataset_names": [FIRST]},
        {"search": "goal"},
        {"harm_categories": ["fraud"]},
        {"seed_types": ["objective"]},
        {"data_types": ["text"]},
    ],
    ids=["dataset_names", "search", "harm_categories", "seed_types", "data_types"],
)
async def test_search_cursor_is_valid_only_for_its_datasets_and_filters(
    client: AsyncClient, sqlite_instance: MemoryInterface, changed: dict[str, Any]
) -> None:
    await _store_two_datasets(sqlite_instance)
    first = (await client.post(SEARCH_URL, json={**SEARCH_BOTH, "limit": 1})).json()
    cursor = first["pagination"]["next_cursor"]
    assert cursor is not None

    response = await client.post(SEARCH_URL, json={**SEARCH_BOTH, "limit": 1, "cursor": cursor, **changed})

    assert response.status_code == 400
    assert response.json()["detail"] == "The cursor is not valid for these datasets and filters"


async def test_search_builds_the_scenario_once_per_request(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await _store_two_datasets(sqlite_instance)
    registry = ScenarioRegistry.get_registry_singleton()

    with (
        patch.object(registry, "create_instance", wraps=registry.create_instance) as build,
        patch.object(registry, "create_and_estimate_async", new_callable=AsyncMock) as estimate,
    ):
        first = await client.post(SEARCH_URL, json={**SEARCH_BOTH, "limit": 2})
        builds_for_first = build.call_count
        cursor = first.json()["pagination"]["next_cursor"]
        second = await client.post(SEARCH_URL, json={**SEARCH_BOTH, "limit": 2, "cursor": cursor})

    assert first.status_code == second.status_code == 200
    # One configured scenario assesses the page's seed groups.
    assert (builds_for_first, build.call_count) == (1, 2)
    estimate.assert_not_awaited()
    assert sorted(_found(first.json()) + _found(second.json())) == [
        (FIRST, "first conversation"),
        (FIRST, "first goal"),
        (SECOND, "second conversation"),
        (SECOND, "second goal"),
    ]


async def test_search_refuses_a_field_it_does_not_define(client: AsyncClient, sqlite_instance: MemoryInterface) -> None:
    await _store_two_datasets(sqlite_instance)

    # A misspelled filter fails instead of searching without it.
    response = await client.post(SEARCH_URL, json={**SEARCH_BOTH, "harm_category": ["fraud"]})

    assert response.status_code == 422
    assert "harm_category" in response.text


@pytest.mark.parametrize("damage", ["conditions_on_a_prompt", "unreadable_origin"])
async def test_search_fails_loudly_on_a_damaged_stored_row(
    client: AsyncClient, sqlite_instance: MemoryInterface, damage: str
) -> None:
    await _store_two_datasets(sqlite_instance)
    objective, prompt = _conversation("damaged conversation", dataset_name=SECOND)
    damaged = SeedEntry(entry=prompt)
    if damage == "conditions_on_a_prompt":
        damaged.conditions = [Refuses().model_dump(mode="json")]
    else:
        damaged.origin = "not an origin"
    async with await sqlite_instance.get_session_async() as session:
        session.add_all([SeedEntry(entry=objective), damaged])
        await session.commit()

    response = await client.post(SEARCH_URL, json={**SEARCH_BOTH, "limit": 10})

    # The stored row is damaged, not the request: a logged server error naming the row, not a mark or a 400.
    assert response.status_code == 500
    assert response.json()["title"] == "Stored data unreadable"
    assert f"Stored seed {prompt.id} in dataset '{SECOND}'" in response.json()["detail"]


async def test_search_pages_datasets_with_the_longest_names(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    # 128 characters outside the BMP are the 256 UTF-16 units a dataset name may hold; a cursor holds no name.
    names = ["\U0001f600" * 127 + ending for ending in ("\U0001f601", "\U0001f602")]
    shared = uuid4()
    added = datetime(2026, 1, 1, tzinfo=UTC)
    await _store(
        sqlite_instance,
        # One group ID stored in both datasets ties on time and group ID, so the smallest seed ID orders them.
        *(
            SeedObjective(
                value=f"goal {index}", dataset_name=name, prompt_group_id=shared, date_added=added, added_by="test"
            )
            for index, name in enumerate(names)
        ),
        SeedObjective(value="other goal", dataset_name=names[0], date_added=added, added_by="test"),
    )

    previews: list[str] = []
    cursor = None
    for _ in range(3):
        response = await client.post(
            SEARCH_URL, json={"target_name": TARGET_NAME, "dataset_names": names, "limit": 1, "cursor": cursor}
        )
        assert response.status_code == 200, response.text
        previews.extend(preview for _, preview in _found(response.json()))
        cursor = response.json()["pagination"]["next_cursor"]
        if cursor is None:
            break

    assert cursor is None
    assert sorted(previews) == ["goal 0", "goal 1", "other goal"]
