# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Background dataset loads through the API, with fake providers and real in-memory storage."""

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pytest
import requests
from datasets import load_dataset
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError
from sqlalchemy.exc import OperationalError

from pyrit.backend.authentication_policy import AuthenticationPolicy
from pyrit.backend.main import app
from pyrit.backend.middleware.auth import EntraAuthMiddleware
from pyrit.backend.routes import datasets
from pyrit.backend.services import get_dataset_service
from pyrit.backend.services.dataset_load_service import (
    DatasetLoadService,
    get_dataset_load_service,
    peek_dataset_load_service,
    reset_dataset_load_service_async,
)
from pyrit.backend.services.service_lifecycle import close_services_async
from pyrit.datasets import SeedDatasetDescriptor, SeedDatasetMetadata, SeedDatasetProvider
from pyrit.datasets.seed_datasets.remote import _ODINDataset, _PromptIntelDataset
from pyrit.exceptions.dataset_exception import DatasetAPIException
from pyrit.memory import MemoryInterface, StorageIO
from pyrit.models import Modality, SeedDataset, SeedObjective, SeedPrompt
from pyrit.scenario.core import dataset_configuration
from unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_completion_async, wait_for_event_async

NAME = "loadable"
KEY = f"dataset:named:{NAME}"
URL = "/api/datasets/loads"
TOKEN = "hf_not_a_real_token"


@pytest.fixture
async def client(patch_central_database, compatibility_headers: dict[str, str]) -> AsyncIterator[AsyncClient]:
    get_dataset_service.cache_clear()
    await reset_dataset_load_service_async()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers=compatibility_headers
    ) as client:
        yield client
    await reset_dataset_load_service_async()
    get_dataset_service.cache_clear()


def _dataset(*values: str) -> SeedDataset:
    return SeedDataset(
        dataset_name=NAME, seeds=[SeedObjective(value=value, dataset_name=NAME, added_by="test") for value in values]
    )


def _provider(*, required: tuple[str, ...] = ()) -> MagicMock:
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = NAME
    provider.required_environment_variables = required
    provider.fetch_dataset_async = AsyncMock(side_effect=lambda **_: _dataset("first", "second"))
    return provider


@contextmanager
def _registered(provider: MagicMock) -> Generator[None, None, None]:
    with (
        patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={NAME: provider}),
        patch.object(SeedDatasetProvider, "get_all_dataset_descriptors_async", return_value={}),
    ):
        yield


def _hold(provider: MagicMock) -> tuple[asyncio.Event, threading.Event]:
    """Make a fetch block its thread, as converting downloaded rows does, until the test releases it."""
    started, release = asyncio.Event(), threading.Event()
    api_loop = asyncio.get_running_loop()

    async def fetch_async(**_: Any) -> SeedDataset:
        api_loop.call_soon_threadsafe(started.set)
        if not release.wait(TEST_WATCHDOG_SECONDS):
            raise TimeoutError("The test never released the provider; the API loop may be blocked.")
        return _dataset("first", "second")

    provider.fetch_dataset_async.side_effect = fetch_async
    return started, release


async def _wait_until_idle_async() -> None:
    for task in list(get_dataset_load_service()._tasks.values()):
        await wait_for_completion_async(future=task)
    # The done callback that forgets a task runs on the next loop iteration.
    await asyncio.sleep(0)


async def _load_async(client: AsyncClient) -> dict[str, Any]:
    started = await client.post(URL, json={"selection_key": KEY})
    assert started.status_code == 202, started.text
    await _wait_until_idle_async()
    return (await client.get(started.headers["Location"])).json()


def _chained(error: Exception, *, cause: Exception) -> Exception:
    error.__cause__ = cause
    return error


def _service_log(caplog: pytest.LogCaptureFixture) -> str:
    records = [record for record in caplog.records if record.name.endswith("dataset_load_service")]
    return "\n".join(logging.Formatter().format(record) for record in records)


def _http_error(status_code: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    return requests.HTTPError(f"{status_code} for https://host/data?token={TOKEN}", response=response)


async def test_load_reports_its_stages_and_stores_readable_rows_async(client: AsyncClient) -> None:
    provider = _provider()
    started, release = _hold(provider)
    seen: list[str] = []
    store = MemoryInterface.add_seed_datasets_to_memory_async

    async def store_async(memory: MemoryInterface, **kwargs: Any) -> None:
        [load] = get_dataset_load_service()._loads.values()
        seen.append(load.status)
        await store(memory, **kwargs)

    with _registered(provider), patch.object(MemoryInterface, "add_seed_datasets_to_memory_async", store_async):
        response = await client.post(URL, json={"selection_key": KEY})
        await wait_for_event_async(event=started, tasks=list(get_dataset_load_service()._tasks.values()))
        location = response.headers["Location"]
        fetching = (await client.get(location)).json()
        release.set()
        await _wait_until_idle_async()
        loaded = (await client.get(location)).json()
    rows = (await client.get("/api/datasets/seeds", params={"selection_key": KEY})).json()

    assert (response.status_code, response.json()["status"]) == (202, "queued")
    assert (fetching["status"], fetching["finished_at"]) == ("fetching", None)
    assert seen == ["storing"]
    assert (loaded["load_id"], loaded["dataset_name"]) == (response.json()["load_id"], NAME)
    assert (loaded["status"], loaded["error"], loaded["possibly_incomplete"]) == ("loaded", None, False)
    assert loaded["finished_at"] is not None
    assert rows["total"] == 2


async def test_status_can_be_read_while_a_provider_blocks_its_thread_async(client: AsyncClient) -> None:
    provider = _provider()
    started, release = _hold(provider)
    with _registered(provider):
        response = await client.post(URL, json={"selection_key": KEY})
        await wait_for_event_async(event=started, tasks=list(get_dataset_load_service()._tasks.values()))
        # The provider thread is blocked and only this coroutine can release it, so the API loop must be free.
        status = await client.get(response.headers["Location"])
        assert not release.is_set()
        release.set()
        await _wait_until_idle_async()

    assert status.json()["status"] == "fetching"


async def test_load_stores_local_media_async(client: AsyncClient, tmp_path: Path) -> None:
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"not really a picture")
    provider = _provider()
    provider.fetch_dataset_async.side_effect = lambda **_: SeedDataset(
        dataset_name=NAME,
        seeds=[SeedPrompt(value=str(picture), data_type="image_path", dataset_name=NAME, added_by="test")],
    )
    with _registered(provider):
        load = await _load_async(client)
    rows = (await client.get("/api/datasets/seeds", params={"selection_key": KEY})).json()

    assert load["status"] == "loaded"
    assert [row["modalities"] for row in rows["items"]] == [["image_path"]]


@pytest.mark.parametrize(("method", "path"), [("POST", URL), ("GET", f"{URL}/00000000-0000-4000-8000-000000000000")])
def test_loads_require_sign_in_when_authentication_is_on(method: str, path: str) -> None:
    secured = FastAPI()
    secured.state.authentication_policy = AuthenticationPolicy(
        mode="entra", tenant_id="tenant", client_id="client", allowed_group_ids=("group",)
    )
    secured.add_middleware(EntraAuthMiddleware)
    secured.include_router(datasets.router, prefix="/api")

    response = TestClient(secured).request(method, path, json={"selection_key": KEY})

    assert response.status_code == 401


@pytest.mark.parametrize(
    ("modalities", "shared_client", "expect_api_thread"),
    [
        ({Modality.TEXT}, False, False),
        ({Modality.TEXT, Modality.IMAGE}, False, False),
        ({Modality.TEXT}, True, False),
        ({Modality.TEXT, Modality.IMAGE}, True, True),
        (None, True, True),
    ],
)
async def test_media_fetch_stays_on_the_loop_that_owns_the_storage_client_async(
    client: AsyncClient,
    sqlite_instance: MemoryInterface,
    modalities: set[Modality] | None,
    shared_client: bool,
    expect_api_thread: bool,
) -> None:
    provider = _provider()
    metadata = SeedDatasetMetadata(modalities=modalities) if modalities else None
    provider.describe_async.return_value = SeedDatasetDescriptor(name=NAME, metadata=metadata)
    threads: list[threading.Thread] = []

    def fetch(**_: Any) -> SeedDataset:
        threads.append(threading.current_thread())
        return _dataset("first")

    provider.fetch_dataset_async.side_effect = fetch
    storage = MagicMock(spec=StorageIO) if shared_client else sqlite_instance.results_storage_io
    with _registered(provider), patch.object(sqlite_instance, "results_storage_io", storage):
        load = await _load_async(client)

    assert load["status"] == "loaded"
    assert [thread is threading.current_thread() for thread in threads] == [expect_api_thread]


async def test_stored_upload_without_a_provider_is_rejected_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(seeds=_dataset("uploaded").seeds)
    with patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={}):
        response = await client.post(URL, json={"selection_key": KEY})

    assert response.status_code == 400
    assert "no registered provider" in response.json()["detail"]
    assert get_dataset_load_service()._loads == {}


async def test_provider_that_cancels_itself_still_finishes_the_load_async(
    client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _provider()
    provider.fetch_dataset_async.side_effect = asyncio.CancelledError
    with _registered(provider):
        started = await client.post(URL, json={"selection_key": KEY})
        await asyncio.wait(get_dataset_load_service()._tasks.values())
        await asyncio.sleep(0)
        failed = (await client.get(started.headers["Location"])).json()

    assert (failed["status"], failed["error"]["code"]) == ("failed", "unexpected")
    logged = _service_log(caplog)
    assert failed["load_id"] in logged
    assert "cancellation the backend didn't request" in logged


async def test_error_escaping_failure_handling_is_logged_without_credentials_async(
    client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _provider(required=("T",))
    provider.fetch_dataset_async.side_effect = ValueError("bad data")
    broken = AsyncMock(side_effect=RuntimeError(f"bookkeeping broke for {TOKEN}"))
    with (
        _registered(provider),
        patch.dict("os.environ", {"T": TOKEN}),
        patch.object(DatasetLoadService, "_record_failure_async", broken),
    ):
        started = await client.post(URL, json={"selection_key": KEY})
        await asyncio.wait(get_dataset_load_service()._tasks.values())
        await asyncio.sleep(0)
        failed = (await client.get(started.headers["Location"])).json()

    logged = _service_log(caplog)
    assert (failed["status"], failed["error"]["code"]) == ("failed", "unexpected")
    assert "Dataset load stopped unexpectedly." in logged
    assert "bookkeeping broke for <T hidden>" in logged
    assert TOKEN not in logged


async def test_stored_dataset_is_reported_as_present_and_kept_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    provider = _provider()
    await sqlite_instance.add_seeds_to_memory_async(seeds=_dataset("edited by hand").seeds)
    with _registered(provider):
        response = await client.post(URL, json={"selection_key": KEY})
    status = (await client.get(response.headers["Location"])).json()
    rows = (await client.get("/api/datasets/seeds", params={"selection_key": KEY})).json()

    assert response.status_code == 200
    assert (status["status"], status["possibly_incomplete"]) == ("already_present", False)
    assert [row["preview"] for row in rows["items"]] == ["edited by hand"]
    provider.fetch_dataset_async.assert_not_awaited()


async def test_dataset_stored_by_another_writer_during_the_load_is_reported_as_present_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    provider = _provider()
    service = get_dataset_load_service()
    with _registered(provider):
        # Holding every slot keeps the accepted load queued while another writer stores the dataset.
        for _ in range(service.MAX_CONCURRENT_LOADS):
            await service._semaphore.acquire()
        response = await client.post(URL, json={"selection_key": KEY})
        await sqlite_instance.add_seeds_to_memory_async(seeds=_dataset("from a scan").seeds)
        for _ in range(service.MAX_CONCURRENT_LOADS):
            service._semaphore.release()
        await _wait_until_idle_async()
        status = (await client.get(response.headers["Location"])).json()

    assert (response.status_code, status["status"]) == (202, "already_present")
    provider.fetch_dataset_async.assert_not_awaited()


async def test_simultaneous_requests_share_one_load_async(client: AsyncClient) -> None:
    provider = _provider()
    started, release = _hold(provider)
    with _registered(provider):
        responses = await asyncio.gather(*(client.post(URL, json={"selection_key": KEY}) for _ in range(5)))
        await wait_for_event_async(event=started, tasks=list(get_dataset_load_service()._tasks.values()))
        responses.append(await client.post(URL, json={"selection_key": KEY}))
        release.set()
        await _wait_until_idle_async()

    assert {response.status_code for response in responses} == {202}
    assert len({response.json()["load_id"] for response in responses}) == 1
    provider.fetch_dataset_async.assert_awaited_once()


@pytest.mark.parametrize(
    ("make_error", "required", "environment", "code"),
    [
        (lambda: requests.ConnectionError("no route"), (), {}, "fetch_failed"),
        (lambda: Exception("Status code: 404"), (), {}, "fetch_failed"),
        (lambda: _http_error(500), (), {}, "fetch_failed"),
        (lambda: _http_error(403), (), {}, "access_denied"),
        (lambda: _chained(FileNotFoundError("gated"), cause=_http_error(403)), ("T",), {"T": TOKEN}, "access_denied"),
        (lambda: _chained(FileNotFoundError("gated"), cause=_http_error(401)), ("T",), {}, "missing_configuration"),
        (lambda: _chained(FileNotFoundError("gated"), cause=_http_error(403)), ("T",), {}, "access_denied"),
        (lambda: ValueError("No API key"), ("T",), {"T": " "}, "missing_configuration"),
        (lambda: httpx.ConnectError("offline"), ("T",), {}, "fetch_failed"),
    ],
    ids=[
        "unreachable",
        "http-status",
        "server-error",
        "forbidden",
        "gated-denial",
        "gated-without-token",
        "denied-with-another-login",
        "blank-key",
        "unreachable-without-token",
    ],
)
async def test_fetch_failure_is_classified_and_can_be_retried_async(
    client: AsyncClient,
    make_error: Callable[[], Exception],
    required: tuple[str, ...],
    environment: dict[str, str],
    code: str,
) -> None:
    provider = _provider(required=required)
    provider.fetch_dataset_async.side_effect = make_error()
    with _registered(provider), patch.dict("os.environ", environment):
        failed = await _load_async(client)
        provider.fetch_dataset_async.side_effect = lambda **_: _dataset("first")
        retried = await _load_async(client)

    assert (failed["status"], failed["error"]["code"], failed["possibly_incomplete"]) == ("failed", code, False)
    assert (retried["status"], retried["error"]) == ("loaded", None)
    assert retried["load_id"] != failed["load_id"]


@pytest.mark.parametrize(
    ("status_code", "environment", "code"),
    [
        (401, {"T": TOKEN}, "access_denied"),
        (401, {}, "missing_configuration"),
        (403, {"T": TOKEN}, "access_denied"),
        (403, {}, "access_denied"),
    ],
)
async def test_gated_hugging_face_dataset_is_classified_async(
    client: AsyncClient, tmp_path: Path, status_code: int, environment: dict[str, str], code: str
) -> None:
    request = httpx.Request("GET", "https://huggingface.co/api/datasets/org/gated")
    gated = GatedRepoError("gated", response=httpx.Response(status_code, request=request))
    provider = _provider(required=("T",))
    # The real loader drops the HTTP error, so this fails if its wording for gated datasets changes.
    provider.fetch_dataset_async.side_effect = lambda **_: load_dataset(
        "org/gated", cache_dir=str(tmp_path), token=TOKEN
    )
    with (
        _registered(provider),
        patch.dict("os.environ", environment),
        patch.object(HfApi, "dataset_info", side_effect=gated),
        patch.object(HfApi, "hf_hub_download", side_effect=gated),
    ):
        failed = await _load_async(client)

    assert (failed["status"], failed["error"]["code"]) == ("failed", code)


@pytest.mark.parametrize(
    ("provider_class", "variable"),
    [(_PromptIntelDataset, "PROMPTINTEL_API_KEY"), (_ODINDataset, "0DIN_API_KEY")],
)
@pytest.mark.parametrize("status_code", [401, 403])
async def test_rejected_api_key_is_reported_as_access_denied_async(
    client: AsyncClient,
    tmp_path: Path,
    provider_class: type[_PromptIntelDataset | _ODINDataset],
    variable: str,
    status_code: int,
) -> None:
    rejected = requests.Response()
    rejected.status_code = status_code
    with patch.dict("os.environ", {variable: TOKEN}):
        provider = provider_class()
        key = f"dataset:named:{provider.dataset_name}"
        with (
            patch.object(
                SeedDatasetProvider, "get_providers_by_name_async", return_value={provider.dataset_name: provider}
            ),
            patch("pyrit.datasets.seed_datasets.remote.odin_dataset.DB_DATA_PATH", tmp_path),
            patch("requests.get", return_value=rejected),
        ):
            started = await client.post(URL, json={"selection_key": key})
            await _wait_until_idle_async()
            failed = (await client.get(started.headers["Location"])).json()

    assert (failed["status"], failed["error"]["code"]) == ("failed", "access_denied")


@pytest.mark.parametrize(
    ("provider_class", "variable"),
    [(_PromptIntelDataset, "PROMPTINTEL_API_KEY"), (_ODINDataset, "0DIN_API_KEY")],
)
async def test_missing_api_key_is_reported_as_missing_configuration_async(
    client: AsyncClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_class: type[_PromptIntelDataset | _ODINDataset],
    variable: str,
) -> None:
    monkeypatch.delenv(variable, raising=False)
    provider = provider_class()
    key = f"dataset:named:{provider.dataset_name}"
    with (
        patch.object(
            SeedDatasetProvider, "get_providers_by_name_async", return_value={provider.dataset_name: provider}
        ),
        patch("pyrit.datasets.seed_datasets.remote.odin_dataset.DB_DATA_PATH", tmp_path),
        patch("requests.get", side_effect=AssertionError("Nothing is requested without a key.")),
    ):
        started = await client.post(URL, json={"selection_key": key})
        await _wait_until_idle_async()
        failed = (await client.get(started.headers["Location"])).json()

    assert (failed["status"], failed["error"]["code"]) == ("failed", "missing_configuration")
    assert variable in failed["error"]["message"]


@pytest.mark.parametrize("failing_step", ["fetch", "classify", "store", "check"])
async def test_failure_log_keeps_error_text_without_credentials_async(
    client: AsyncClient, caplog: pytest.LogCaptureFixture, failing_step: str
) -> None:
    secret = OperationalError(
        f"INSERT {TOKEN}", {"value": TOKEN}, Exception(f"database is locked at https://host/data?sig={TOKEN}")
    )
    provider = _provider(required=("T",))
    patches = ExitStack()
    if failing_step in ("fetch", "classify"):
        provider.fetch_dataset_async.side_effect = _chained(ValueError(TOKEN), cause=secret)
    else:
        patches.enter_context(patch.object(MemoryInterface, "add_seed_datasets_to_memory_async", side_effect=secret))
    if failing_step == "classify":
        patches.enter_context(patch.object(DatasetLoadService, "_describe_failure", side_effect=secret))
    if failing_step == "check":
        stored = AsyncMock(side_effect=[False, secret])
        patches.enter_context(patch.object(DatasetLoadService, "_is_stored_async", stored))
    with _registered(provider), patch.dict("os.environ", {"T": TOKEN}), patches:
        failed = await _load_async(client)

    logged = _service_log(caplog)
    assert failed["status"] == "failed"
    assert TOKEN not in logged
    assert failed["load_id"] in logged
    assert "OperationalError" in logged
    assert "database is locked at https://host/data" in logged


async def test_failure_response_leaves_out_the_providers_text_async(client: AsyncClient) -> None:
    provider = _provider(required=("T",))
    provider.fetch_dataset_async.side_effect = ConnectionError(f"Rejected https://host/data?sig={TOKEN} for {TOKEN}")
    with _registered(provider), patch.dict("os.environ", {"T": TOKEN}):
        failed = await _load_async(client)

    assert failed["status"] == "failed"
    assert TOKEN not in str(failed)


async def test_invalid_provider_data_fails_without_storing_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    provider = _provider()
    provider.fetch_dataset_async.side_effect = lambda **_: SeedDataset(
        dataset_name=NAME, seeds=[SeedObjective(value="objective", dataset_name="elsewhere")]
    )
    with _registered(provider):
        failed = await _load_async(client)

    assert (failed["status"], failed["error"]["code"]) == ("failed", "invalid_data")
    assert list(await sqlite_instance.get_seed_dataset_names_async()) == []


async def test_storage_failure_that_stored_nothing_can_be_retried_async(client: AsyncClient) -> None:
    failure = OperationalError("INSERT", {}, Exception("database is locked"))
    with _registered(_provider()):
        with patch.object(MemoryInterface, "add_seed_datasets_to_memory_async", side_effect=failure):
            failed = await _load_async(client)
        retried = await _load_async(client)

    assert (failed["error"]["code"], failed["possibly_incomplete"]) == ("storage_failed", False)
    assert retried["status"] == "loaded"


async def test_partly_stored_dataset_is_not_reported_as_complete_on_retry_async(client: AsyncClient) -> None:
    store = MemoryInterface.add_seeds_to_memory_async

    async def store_first_then_fail_async(memory: MemoryInterface, **kwargs: Any) -> None:
        await store(memory, seeds=_dataset("first").seeds)
        raise OperationalError("INSERT", {}, Exception("disk is full"))

    with _registered(_provider()):
        with patch.object(MemoryInterface, "add_seeds_to_memory_async", store_first_then_fail_async):
            failed = await _load_async(client)
        again = await client.post(URL, json={"selection_key": KEY})
        deleted = await client.delete("/api/datasets", params={"selection_key": KEY})
        reloaded = await _load_async(client)
        present = await client.post(URL, json={"selection_key": KEY})

    assert (failed["error"]["code"], failed["possibly_incomplete"]) == ("storage_failed", True)
    assert "Delete the dataset" in failed["error"]["message"]
    assert (again.json()["status"], again.json()["possibly_incomplete"]) == ("already_present", True)
    assert deleted.status_code in (200, 202)
    assert (reloaded["status"], reloaded["possibly_incomplete"]) == ("loaded", False)
    assert (present.json()["status"], present.json()["possibly_incomplete"]) == ("already_present", False)


async def test_deleting_a_partial_dataset_clears_its_flag_for_any_later_load_async(client: AsyncClient) -> None:
    store = MemoryInterface.add_seeds_to_memory_async

    async def store_first_then_fail_async(memory: MemoryInterface, **kwargs: Any) -> None:
        await store(memory, seeds=_dataset("first").seeds)
        raise OperationalError("INSERT", {}, Exception("disk is full"))

    with _registered(_provider()):
        with patch.object(MemoryInterface, "add_seeds_to_memory_async", store_first_then_fail_async):
            failed = await _load_async(client)
        deleted = await client.delete("/api/datasets", params={"selection_key": KEY})
        loaded = await client.post("/api/datasets/load", json={"selection_key": KEY})
        present = await client.post(URL, json={"selection_key": KEY})

    assert failed["possibly_incomplete"] is True
    assert deleted.status_code in (200, 202)
    assert loaded.status_code == 200, loaded.text
    assert (present.json()["status"], present.json()["possibly_incomplete"]) == ("already_present", False)


async def test_memory_read_failure_before_storing_is_a_storage_failure_async(client: AsyncClient) -> None:
    failure = OperationalError("SELECT", {}, Exception("database is locked"))
    # The load reads memory when it starts, and again when preparing decides what is missing.
    names = AsyncMock(side_effect=[[], failure])
    with _registered(_provider()), patch.object(MemoryInterface, "get_seed_dataset_names_async", names):
        failed = await _load_async(client)

    assert (failed["status"], failed["error"]["code"], failed["possibly_incomplete"]) == (
        "failed",
        "storage_failed",
        False,
    )
    assert failed["error"]["message"] == "Reading memory failed. See the server log."


async def test_storage_failure_with_unreadable_memory_stays_possibly_incomplete_async(client: AsyncClient) -> None:
    failure = OperationalError("INSERT", {}, Exception("connection lost"))

    async def fail_async(memory: MemoryInterface, **_: Any) -> None:
        broken.start()
        raise failure

    broken = patch.object(MemoryInterface, "get_seed_dataset_names_async", side_effect=failure)
    with _registered(_provider()), patch.object(MemoryInterface, "add_seed_datasets_to_memory_async", fail_async):
        try:
            failed = await _load_async(client)
        finally:
            broken.stop()

    assert (failed["error"]["code"], failed["possibly_incomplete"]) == ("storage_failed", True)
    assert "couldn't be checked" in failed["error"]["message"]


async def test_failure_that_cannot_be_classified_still_finishes_the_load_async(client: AsyncClient) -> None:
    provider = _provider()
    provider.fetch_dataset_async.side_effect = ValueError("bad data")
    classify = patch.object(
        DatasetLoadService, "_missing_environment_variables", side_effect=RuntimeError("lookup failed")
    )
    with _registered(provider), classify:
        failed = await _load_async(client)

    assert (failed["status"], failed["error"]["code"]) == ("failed", "unexpected")
    assert failed["finished_at"] is not None


async def test_request_overtaken_by_a_partial_load_keeps_its_warning_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    service = get_dataset_load_service()

    async def missing_async(_: str) -> bool:
        # Another load stores part of the dataset after this request saw that it was missing.
        await sqlite_instance.add_seeds_to_memory_async(seeds=_dataset("first").seeds)
        service._possibly_incomplete.add(NAME)
        return False

    with _registered(_provider()), patch.object(service, "_is_stored_async", missing_async):
        load = await _load_async(client)

    assert (load["status"], load["possibly_incomplete"]) == ("already_present", True)


@pytest.mark.parametrize("selection_key", ["dataset:named:no_provider", "dataset:unnamed", "not-a-key"])
async def test_invalid_selection_is_rejected_without_a_load_async(client: AsyncClient, selection_key: str) -> None:
    with patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={}):
        response = await client.post(URL, json={"selection_key": selection_key})

    assert response.status_code == 400
    assert get_dataset_load_service()._loads == {}


async def test_browsing_never_starts_a_load_async(client: AsyncClient) -> None:
    provider = _provider()
    with _registered(provider):
        listed = await client.get("/api/datasets")
        seeds = await client.get("/api/datasets/seeds", params={"selection_key": KEY})
        unknown = await client.get(f"{URL}/{uuid4()}")

    assert (listed.status_code, seeds.status_code, unknown.status_code) == (200, 200, 404)
    provider.fetch_dataset_async.assert_not_awaited()


async def test_load_is_unknown_after_the_runtime_is_replaced_async(client: AsyncClient) -> None:
    with _registered(_provider()):
        loaded = await _load_async(client)
    await close_services_async()
    response = await client.get(f"{URL}/{loaded['load_id']}")

    assert peek_dataset_load_service() is not None
    assert response.status_code == 404
    assert "outcome is unknown" in response.json()["detail"]


async def test_shutdown_waits_for_a_blocked_provider_to_stop_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    provider = _provider()
    started, release = _hold(provider)
    service = get_dataset_load_service()
    with _registered(provider):
        load = await service.start_async(selection_key=KEY)
        await wait_for_event_async(event=started, tasks=list(service._tasks.values()))
        assert service.has_active_work()
        shutdown = asyncio.create_task(service.shutdown_async())
        try:
            rejected = await client.post(URL, json={"selection_key": KEY})
            # The provider can still write files, so neither shutdown nor the writer lock may let go yet.
            assert not shutdown.done()
            assert [name for _, _, name in dataset_configuration._dataset_writers] == [NAME]
        finally:
            release.set()
        await wait_for_completion_async(future=shutdown)

    interrupted = service.get(load.load_id)
    assert interrupted.error is not None
    assert (interrupted.status, interrupted.error.code) == ("failed", "interrupted")
    assert rejected.status_code == 503
    assert dataset_configuration._dataset_writers == {}
    assert list(await sqlite_instance.get_seed_dataset_names_async()) == []


async def test_shutdown_waits_for_threads_of_a_provider_on_the_api_loop_async(
    client: AsyncClient, sqlite_instance: MemoryInterface
) -> None:
    provider = _provider()
    provider.describe_async.return_value = SeedDatasetDescriptor(name=NAME)
    started, release = asyncio.Event(), threading.Event()

    async def fetch_async(**_: Any) -> SeedDataset:
        started.set()
        # Cancelling this coroutine wouldn't stop the thread, which can still be writing a download.
        await asyncio.to_thread(release.wait, TEST_WATCHDOG_SECONDS)
        return _dataset("first")

    provider.fetch_dataset_async.side_effect = fetch_async
    service = get_dataset_load_service()
    with _registered(provider), patch.object(sqlite_instance, "results_storage_io", MagicMock(spec=StorageIO)):
        load = await service.start_async(selection_key=KEY)
        await wait_for_event_async(event=started, tasks=list(service._tasks.values()))
        shutdown = asyncio.create_task(service.shutdown_async())
        try:
            rejected = await client.post(URL, json={"selection_key": KEY})
            assert not shutdown.done()
            assert [name for _, _, name in dataset_configuration._dataset_writers] == [NAME]
        finally:
            release.set()
        await wait_for_completion_async(future=shutdown)

    interrupted = service.get(load.load_id)
    assert interrupted.error is not None
    assert (interrupted.error.code, rejected.status_code) == ("interrupted", 503)
    assert dataset_configuration._dataset_writers == {}
    assert list(await sqlite_instance.get_seed_dataset_names_async()) == []


async def test_shutdown_stops_a_provider_at_its_next_await_async(client: AsyncClient) -> None:
    provider = _provider()
    started = asyncio.Event()
    api_loop = asyncio.get_running_loop()
    stopped = threading.Event()

    async def fetch_async(**_: Any) -> SeedDataset:
        api_loop.call_soon_threadsafe(started.set)
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return _dataset("never")

    provider.fetch_dataset_async.side_effect = fetch_async
    service = get_dataset_load_service()
    with _registered(provider):
        await service.start_async(selection_key=KEY)
        await wait_for_event_async(event=started, tasks=list(service._tasks.values()))
        await wait_for_completion_async(future=asyncio.create_task(service.shutdown_async()))

    assert stopped.is_set()


async def test_shutdown_lets_storing_finish_async(client: AsyncClient) -> None:
    service = get_dataset_load_service()
    storing, release = asyncio.Event(), asyncio.Event()
    store = MemoryInterface.add_seed_datasets_to_memory_async

    async def store_async(memory: MemoryInterface, **kwargs: Any) -> None:
        storing.set()
        await release.wait()
        await store(memory, **kwargs)

    with (
        _registered(_provider()),
        patch.object(MemoryInterface, "add_seed_datasets_to_memory_async", store_async),
    ):
        load = await service.start_async(selection_key=KEY)
        await wait_for_event_async(event=storing, tasks=list(service._tasks.values()))
        shutdown = asyncio.create_task(service.shutdown_async())
        await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        await wait_for_completion_async(future=shutdown)

    assert service.get(load.load_id).status == "loaded"


async def test_history_drops_the_loads_that_finished_first_async(client: AsyncClient) -> None:
    provider = _provider()
    started, release = _hold(provider)
    other = "dataset:named:stored"
    with (
        _registered(provider),
        patch.object(DatasetLoadService, "MAX_FINISHED_LOADS", 2),
        patch.object(
            SeedDatasetProvider,
            "get_providers_by_name_async",
            side_effect=lambda *, dataset_names: dict.fromkeys(dataset_names, provider),
        ),
        patch.object(DatasetLoadService, "_is_stored_async", AsyncMock(side_effect=lambda name: name != NAME)),
    ):
        service = get_dataset_load_service()
        slow = await service.start_async(selection_key=KEY)
        await wait_for_event_async(event=started, tasks=list(service._tasks.values()))
        quick = [await service.start_async(selection_key=other) for _ in range(3)]
        release.set()
        await _wait_until_idle_async()

    assert list(service._loads) == [quick[2].load_id, slow.load_id]
    with pytest.raises(DatasetAPIException):
        service.get(quick[0].load_id)
