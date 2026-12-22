# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Exact lists of stored and typed seed groups: row issues, listed problems, and launch media."""

import json
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from pyrit.backend.main import app
from pyrit.backend.services import ScenarioRunService, get_scenario_service
from pyrit.backend.services.dataset_example_fingerprint import dataset_example_fingerprint
from pyrit.backend.services.scenario_run_service import _LAUNCH_REQUEST_METADATA_KEY, reset_scenario_run_service_async
from pyrit.backend.services.staged_media import staged_media_store
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import AzureBlobStorageIO, MemoryInterface, SeedEntry
from pyrit.models import (
    STAGED_UPLOAD_PREFIX,
    DatasetExampleSelection,
    DatasetExampleSelectionError,
    ScenarioResult,
    Seed,
    SeedGroupInput,
    SeedGroupInputMedia,
    SeedGroupInputTurn,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.models.request_limits import MAX_ITEMS
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    DatasetSource,
    Scenario,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import SubStringScorer
from unit.mocks import MockPromptTarget

FIRST = "seed-groups-first"
SCENARIO_NAME = "test.exact_seed_groups"
OWN_DATA_SCENARIO_NAME = "test.own_data_seed_groups"
OWN_DATA_REASON = "Runs only the prompts it builds from its own corpus."
TARGET_NAME = "seed-groups-target"
ESTIMATE_URL = f"/api/scenarios/catalog/{SCENARIO_NAME}/estimate"
READINESS_URL = f"/api/scenarios/catalog/{SCENARIO_NAME}/readiness"
UPLOAD = f"{STAGED_UPLOAD_PREFIX}6f0c9a52-1f3e-4d7a-9a51-0c2b8e7d4f13"
PNG = b"\x89PNG\r\n\x1a\nimage"
RESULTS_CONTAINER = "https://account.blob.core.windows.net/results"

pytestmark = pytest.mark.usefixtures("block_dataset_provider_lookup")

_ADAPTING = AttackTechniqueFactory(
    name="direct",
    attack_class=PromptSendingAttack,
    requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)),
)


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _SeedGroupScenario(Scenario):
    """Stops when it builds attacks, after its population resolved."""

    def __init__(self) -> None:
        super().__init__(
            version=1,
            technique_class=_Technique,
            objective_scorer=SubStringScorer(substring="yes"),
            default_dataset_config=DatasetAttackConfiguration(sources=[DatasetSource(name="unused-default")]),
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        raise RuntimeError("stop before execution")


class _OwnDataScenario(_SeedGroupScenario):
    EXACT_SELECTION_UNSUPPORTED_REASON = OWN_DATA_REASON


@pytest.fixture
async def client(
    patch_central_database: MagicMock, compatibility_headers: dict[str, str]
) -> AsyncIterator[AsyncClient]:
    registry = ScenarioRegistry.get_registry_singleton()
    registry.register_class(_SeedGroupScenario, name=SCENARIO_NAME)
    registry.register_class(_OwnDataScenario, name=OWN_DATA_SCENARIO_NAME)
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name=TARGET_NAME, replace=True)
    get_scenario_service.cache_clear()
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        with (
            patch.object(
                AttackTechniqueRegistry.get_registry_singleton(), "get_factories", return_value={"direct": _ADAPTING}
            ),
        ):
            async with AsyncClient(transport=transport, base_url="http://test", headers=compatibility_headers) as http:
                yield http
    finally:
        await reset_scenario_run_service_async()
        registry._classes.pop(SCENARIO_NAME, None)
        registry._classes.pop(OWN_DATA_SCENARIO_NAME, None)
        registry._metadata_cache = None
        get_scenario_service.cache_clear()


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


async def _reference(memory: MemoryInterface, *, dataset_name: str, example_id: UUID) -> dict[str, str]:
    found = await memory.get_seed_examples_by_ids_async(dataset_name=dataset_name, example_ids=[example_id])
    key = f"dataset:named:{dataset_name}"
    fingerprint = dataset_example_fingerprint(selection_key=key, example_id=example_id, members=found[example_id])
    return {"selection_key": key, "example_id": str(example_id), "fingerprint": fingerprint}


def _issues(payload: dict[str, Any]) -> list[tuple[int, str | None, str]]:
    return [(issue["index"], issue["technique"], issue["outcome"]) for issue in payload["seed_group_issues"]]


async def test_catalog_says_whether_each_scenario_runs_an_exact_list(client: AsyncClient) -> None:
    supported = await client.get(f"/api/scenarios/catalog/{SCENARIO_NAME}")
    unsupported = await client.get(f"/api/scenarios/catalog/{OWN_DATA_SCENARIO_NAME}")

    assert supported.status_code == 200
    assert supported.json()["exact_selection"] == {
        "unsupported_reason": None,
        "max_seed_groups": MAX_ITEMS,
        "supported": True,
    }
    assert unsupported.status_code == 200
    assert unsupported.json()["exact_selection"] == {
        "unsupported_reason": OWN_DATA_REASON,
        "max_seed_groups": MAX_ITEMS,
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
        "example_selection": {
            "examples": [
                await _reference(sqlite_instance, dataset_name=FIRST, example_id=conversation[0].prompt_group_id),
                await _reference(sqlite_instance, dataset_name=FIRST, example_id=lone.id),
                {"objective": "typed goal", "harm_categories": ["violence"]},
                typed_conversation,
            ]
        }
    }

    with patch.object(staged_media_store, "read_async", side_effect=AssertionError("a preview never reads uploads")):
        readiness = await client.post(READINESS_URL, json={**body, "target_name": TARGET_NAME})
        estimate = await client.post(ESTIMATE_URL, json={**body, "target_name": TARGET_NAME})

    assert readiness.status_code == 200
    assert _issues(readiness.json()) == [(0, "direct", "adapted"), (3, "direct", "adapted")]
    assert estimate.status_code == 200
    assert estimate.json()["dataset_size"] == {"kind": "bounded", "value": 4}
    assert "seed_group_issues" not in estimate.json()


async def test_estimate_and_launch_list_every_changed_and_deleted_row(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    seeds = [SeedObjective(value=f"goal {index}", dataset_name=FIRST, added_by="test") for index in range(4)]
    await _store(sqlite_instance, *seeds)
    references = [await _reference(sqlite_instance, dataset_name=FIRST, example_id=seed.id) for seed in seeds]
    body = {"example_selection": {"examples": [references[0], {"objective": "typed goal"}, *references[1:]]}}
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
        assert [(item["index"], item["code"], item["example_id"]) for item in problem["problems"]] == [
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
    reference = await _reference(sqlite_instance, dataset_name=FIRST, example_id=seed.id)
    body = {"example_selection": {"examples": [{"objective": "typed goal"}, reference]}}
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
        "example_selection": {
            "examples": [
                {"objective": "typed goal"},
                {"objective": "image goal", "turns": [{"media": [{"data_type": "image_path", "value": UPLOAD}]}]},
            ]
        }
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
    assert problem["detail"].startswith("media_unavailable: index=1 Attachment upload expired.")
    assert [(item["index"], item["code"], item.get("example_id")) for item in problem["problems"]] == [
        (1, "media_unavailable", None)
    ]


def _image_group(objective: str, value: str, *, mime_type: str | None = None) -> SeedGroupInput:
    media = SeedGroupInputMedia(data_type="image_path", value=value, mime_type=mime_type)
    return SeedGroupInput(objective=objective, turns=[SeedGroupInputTurn(text="look", media=[media])])


def _run_registry(*, error: Exception | None = None) -> MagicMock:
    registry = MagicMock(spec=ScenarioRegistry)
    registry.get_class.return_value = _SeedGroupScenario
    registry.create_and_initialize_async = AsyncMock(return_value=MagicMock(spec=Scenario), side_effect=error)
    return registry


async def _prepare_async(*, registry: MagicMock, selection: DatasetExampleSelection) -> None:
    service = ScenarioRunService()
    with (
        patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
        patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
        patch.object(type(service._configuration_resolver), "resolve_target", return_value=MockPromptTarget()),
    ):
        await service._prepare_run_async(
            request=RunScenarioRequest(scenario_name=SCENARIO_NAME, target_name="target", example_selection=selection)
        )


def _saved_media_values(registry: MagicMock) -> list[str]:
    saved = registry.create_and_initialize_async.call_args.kwargs["initial_metadata"][_LAUNCH_REQUEST_METADATA_KEY]
    return [
        media["value"]
        for example in saved["example_selection"]["examples"]
        for turn in example["turns"]
        for media in turn["media"]
    ]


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
            selection=DatasetExampleSelection(examples=[_image_group("image goal", upload, mime_type="image/png")]),
        )

    (stored,) = _saved_media_values(registry)
    assert not stored.startswith(STAGED_UPLOAD_PREFIX)
    assert Path(stored).read_bytes() == PNG
    assert Path(stored) in _media_files(sqlite_instance)
    run_config = registry.create_and_initialize_async.call_args.kwargs["dataset_config"]
    ((group,),) = [run_config._inline_attack_groups()]
    assert [(prompt.value, prompt.data_type) for prompt in group.prompts] == [("look", "text"), (stored, "image_path")]


async def _saved_typed_media_run_async(tmp_path: Path) -> tuple[MagicMock, str]:
    """Launch a typed group with an uploaded image; return the stored run and its saved media path."""
    registry = _run_registry()
    with patch.object(staged_media_store, "_directory", tmp_path / "uploads"):
        upload = await staged_media_store.stage_async(PNG)
        await _prepare_async(
            registry=registry,
            selection=DatasetExampleSelection(examples=[_image_group("image goal", upload, mime_type="image/png")]),
        )
    (path,) = _saved_media_values(registry)
    stored = MagicMock(spec=ScenarioResult)
    stored.id = uuid4()
    # The saved launch request goes through JSON, as the stored run's metadata does.
    saved = registry.create_and_initialize_async.call_args.kwargs["initial_metadata"][_LAUNCH_REQUEST_METADATA_KEY]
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
    assert rerun.example_selection is not None
    (group,) = rerun.example_selection.examples
    assert isinstance(group, SeedGroupInput)
    assert [media.value for media in group.turns[0].media] == [path]

    rerun_registry = _run_registry()
    with patch.object(staged_media_store, "read_async", side_effect=AssertionError("no upload is read again")):
        await _prepare_async(registry=rerun_registry, selection=rerun.example_selection)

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
    resume_registry.create_and_initialize_async.assert_awaited_once()
    assert resume_registry.create_and_initialize_async.call_args.kwargs["dataset_config"]._inline_attack_groups() == []


@pytest.mark.usefixtures("patch_central_database")
async def test_a_failed_launch_removes_the_media_it_saved_and_keeps_stored_files(
    sqlite_instance: MemoryInterface, managed_media_path: Path, tmp_path: Path
) -> None:
    registry = _run_registry(error=RuntimeError("initialization failed"))
    files = _media_files(sqlite_instance)
    with patch.object(staged_media_store, "_directory", tmp_path / "uploads"):
        upload = await staged_media_store.stage_async(PNG)
        selection = DatasetExampleSelection(
            examples=[
                _image_group("stored image", str(managed_media_path)),
                _image_group("uploaded image", upload, mime_type="image/png"),
            ]
        )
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
        selection = DatasetExampleSelection(examples=[_image_group("image", upload, mime_type="image/png")])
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
        selection = DatasetExampleSelection(
            examples=[
                _image_group("first image", upload, mime_type="image/png"),
                _image_group("second image", upload, mime_type="image/png"),
            ]
        )
        await _prepare_async(registry=registry, selection=selection)

    first, second = _saved_media_values(registry)
    assert first == second
    assert _media_files(sqlite_instance) - files == {Path(first)}


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_refuses_a_typed_media_url_under_local_results_storage(sqlite_instance: MemoryInterface) -> None:
    registry = _run_registry()
    selection = DatasetExampleSelection(
        examples=[SeedGroupInput(objective="goal"), _image_group("image", "https://example.com/picture.png")]
    )

    with pytest.raises(DatasetExampleSelectionError) as caught:
        await _prepare_async(registry=registry, selection=selection)

    # A URL would be sent as is and fail only when an attack reads it.
    assert [(problem.index, problem.code) for problem in caught.value.problems] == [(1, "media_unavailable")]
    assert "Upload the file instead" in str(caught.value)
    registry.create_and_initialize_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("exists", [True, False], ids=["stored", "gone"])
async def test_launch_keeps_a_blob_media_url_only_while_its_file_exists(
    sqlite_instance: MemoryInterface, exists: bool
) -> None:
    url = f"{RESULTS_CONTAINER}/prompt-memory-entries/images/a.png"
    storage = MagicMock(spec=AzureBlobStorageIO)
    storage.is_file_async = AsyncMock(return_value=exists)
    registry = _run_registry()
    selection = DatasetExampleSelection(examples=[_image_group("image", url)])

    with (
        patch.object(sqlite_instance, "results_path", RESULTS_CONTAINER),
        patch.object(sqlite_instance, "results_storage_io", storage),
    ):
        if exists:
            await _prepare_async(registry=registry, selection=selection)
        else:
            with pytest.raises(DatasetExampleSelectionError, match="no longer exists") as caught:
                await _prepare_async(registry=registry, selection=selection)
            assert [(problem.index, problem.code) for problem in caught.value.problems] == [(0, "media_unavailable")]

    storage.is_file_async.assert_awaited_once_with(url)
    if exists:
        assert _saved_media_values(registry) == [url]
    else:
        registry.create_and_initialize_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_launch_saves_the_stored_file_an_api_media_reference_names(managed_media_path: Path) -> None:
    registry = _run_registry()
    selection = DatasetExampleSelection(
        examples=[_image_group("image", f"/api/media?path={quote(str(managed_media_path))}")]
    )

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

    with pytest.raises(DatasetExampleSelectionError, match="outside the allowed results directory") as caught:
        await _prepare_async(
            registry=registry, selection=DatasetExampleSelection(examples=[_image_group("image", value)])
        )

    assert [(problem.index, problem.code) for problem in caught.value.problems] == [(0, "media_unavailable")]
    assert {path for path in results.rglob("*") if path.is_file()} == files_before
    registry.create_and_initialize_async.assert_not_called()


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
    selection = DatasetExampleSelection(examples=[SeedGroupInput(objective="goal"), _image_group("image", str(path))])

    with pytest.raises(DatasetExampleSelectionError) as caught:
        await _prepare_async(registry=registry, selection=selection)

    assert caught.value.code == "media_unavailable"
    assert [(problem.index, problem.code) for problem in caught.value.problems] == [(1, "media_unavailable")]
    assert detail in str(caught.value)
    assert str(path) not in str(caught.value)
    registry.create_and_initialize_async.assert_not_called()
