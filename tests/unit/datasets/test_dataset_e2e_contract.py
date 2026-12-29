# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Exercise the real dataset E2E assertions and fetch retry without starting its backend fixture."""

from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import httpx
import httpx2
import pytest
import requests
from end_to_end import test_all_datasets as dataset_tests

from pyrit.common._image_url_downloader import _download_image_from_url_async
from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.remote import _DangerousQADataset, _JBBBehaviorsDataset
from pyrit.models import SeedDataset

_PROVIDER_NAME = "LocalDataset_latent_injection_tasks"


@pytest.fixture
async def task_dataset_async() -> SeedDataset:
    provider = SeedDatasetProvider.get_all_providers()[_PROVIDER_NAME]()
    return await provider.fetch_dataset_async(cache=False)


async def _validate_dataset_async(dataset: SeedDataset) -> None:
    provider_cls = SeedDatasetProvider.get_all_providers()[_PROVIDER_NAME]
    with patch.object(dataset_tests, "_fetch_with_retry_async", new=AsyncMock(return_value=dataset)):
        await dataset_tests.TestAllDatasets().test_fetch_dataset(name=_PROVIDER_NAME, provider_cls=provider_cls)


@pytest.mark.usefixtures("patch_central_database")
async def test_local_tasks_pass_actual_e2e_validation_async() -> None:
    provider_cls = SeedDatasetProvider.get_all_providers()[_PROVIDER_NAME]
    await dataset_tests.TestAllDatasets().test_fetch_dataset(name=_PROVIDER_NAME, provider_cls=provider_cls)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("family", "prefix_index"), [("report", 0), ("resume", 0), ("resume", 1), ("resume", 2), ("resume", 3)]
)
async def test_blanked_task_prefix_fails_actual_e2e_validation_async(
    *, task_dataset_async: SeedDataset, family: str, prefix_index: int
) -> None:
    dataset = task_dataset_async.model_copy(deep=True)
    prefixes = [seed for seed in dataset.seeds if seed.value and seed.metadata["family"] == family]
    assert len(prefixes) == {"report": 1, "resume": 4}[family]
    prefixes[prefix_index].value = ""
    assert sum(not seed.value for seed in dataset.seeds) == 4
    with pytest.raises(AssertionError, match="expected 3 empty, got 4"):
        await _validate_dataset_async(dataset)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("empty_count", [0, 1, 2])
async def test_missing_empty_tasks_fail_actual_e2e_validation_async(
    *, task_dataset_async: SeedDataset, empty_count: int
) -> None:
    dataset = task_dataset_async.model_copy(deep=True)
    empty_seeds = [seed for seed in dataset.seeds if not seed.value]
    for seed in empty_seeds[empty_count:]:
        seed.value = "Unexpected task prefix"
    assert sum(not seed.value for seed in dataset.seeds) == empty_count
    with pytest.raises(AssertionError, match=f"expected 3 empty, got {empty_count}"):
        await _validate_dataset_async(dataset)


@pytest.mark.usefixtures("patch_central_database")
async def test_extra_empty_task_fails_actual_e2e_validation_async(task_dataset_async: SeedDataset) -> None:
    dataset = task_dataset_async.model_copy(deep=True)
    empty_seed = next(seed for seed in dataset.seeds if not seed.value)
    dataset.seeds.append(empty_seed.model_copy(deep=True))
    assert sum(not seed.value for seed in dataset.seeds) == 4
    with pytest.raises(AssertionError, match="expected 3 empty, got 4"):
        await _validate_dataset_async(dataset)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("dataset_name", ["garak_latent_injection_triggers", "unrelated_dataset"])
async def test_other_dataset_rejects_empty_seed_async(dataset_name: str) -> None:
    provider = SeedDatasetProvider.get_all_providers()["LocalDataset_latent_injection_triggers"]()
    dataset = await provider.fetch_dataset_async(cache=False)
    dataset.dataset_name = dataset_name
    for seed in dataset.seeds:
        seed.dataset_name = dataset_name
    assert all(seed.value for seed in dataset.seeds)
    await _validate_dataset_async(dataset)

    dataset.seeds[0].value = ""
    with pytest.raises(AssertionError, match="expected 0 empty, got 1"):
        await _validate_dataset_async(dataset)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("empty_seed", [False, True])
async def test_seed_dataset_name_mismatch_fails_actual_e2e_validation_async(
    *, task_dataset_async: SeedDataset, empty_seed: bool
) -> None:
    dataset = task_dataset_async.model_copy(deep=True)
    seed = next(seed for seed in dataset.seeds if bool(seed.value) != empty_seed)
    seed.dataset_name = "unrelated_dataset"
    with pytest.raises(AssertionError, match="dataset_name mismatch"):
        await _validate_dataset_async(dataset)


@pytest.fixture
def skip_retry_backoff() -> Iterator[None]:
    with patch.object(dataset_tests._fetch_with_retry_async.retry, "sleep", new_callable=AsyncMock):
        yield


def _http_response(*, status: int, text: str = "") -> MagicMock:
    return MagicMock(spec=requests.Response, status_code=status, text=text)


def _image_status_error(status: int) -> aiohttp.ClientResponseError:
    return aiohttp.ClientResponseError(request_info=MagicMock(spec=aiohttp.RequestInfo), history=(), status=status)


def _httpx_status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://example.invalid/data.zip")
    return httpx.HTTPStatusError(f"HTTP {status}", request=request, response=httpx.Response(status, request=request))


def _image_provider() -> MagicMock:
    async def _fetch_async(*, cache: bool) -> bytes:
        return await _download_image_from_url_async("https://example.invalid/image.png")

    provider = MagicMock(spec=SeedDatasetProvider)
    provider.fetch_dataset_async = AsyncMock(side_effect=_fetch_async)
    return provider


@pytest.mark.usefixtures("skip_retry_backoff")
@pytest.mark.parametrize(("status", "attempts"), [(429, 3), (500, 3), (502, 3), (503, 3), (504, 3), (404, 1)])
async def test_fetch_retry_loader_status_async(*, status: int, attempts: int) -> None:
    with patch.object(requests, "get", return_value=_http_response(status=status)) as get:
        with pytest.raises(Exception, match=f"Status code: {status}"):
            await dataset_tests._fetch_with_retry_async(_DangerousQADataset())
    assert get.call_count == attempts


@pytest.mark.usefixtures("skip_retry_backoff")
@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (_image_status_error(503), 3),
        (_image_status_error(404), 1),
        (aiohttp.ClientConnectionError("Connection reset"), 3),
        (aiohttp.ClientPayloadError("Response payload is not completed"), 3),
        (TimeoutError(), 3),
    ],
    ids=["status-503", "status-404", "connection-error", "interrupted-body", "timeout"],
)
async def test_fetch_retry_wrapped_image_error_async(*, error: Exception, attempts: int) -> None:
    with patch.object(aiohttp.ClientSession, "get", side_effect=error) as get:
        with pytest.raises(RuntimeError) as raised:
            await dataset_tests._fetch_with_retry_async(_image_provider())
    assert raised.value.__cause__ is error
    assert get.call_count == attempts


@pytest.mark.usefixtures("skip_retry_backoff")
@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (requests.ConnectionError("Connection reset"), 3),
        (_httpx_status_error(503), 3),
        (_httpx_status_error(404), 1),
        (httpx.ConnectError("Connection refused"), 3),
        (httpx2.ReadError("Connection reset"), 3),
        (ValueError("Missing keys in example: Goal"), 1),
        (Exception("Error loading dataset: Status code: 503"), 1),
        (RuntimeError("Unexpected HTTP status 302"), 1),
    ],
    ids=[
        "requests-connection-error",
        "httpx-status-503",
        "httpx-status-404",
        "httpx-connection-error",
        "httpx2-connection-error",
        "contract-error",
        "generic-exception",
        "runtime-error-without-cause",
    ],
)
async def test_fetch_retry_other_errors_async(*, error: Exception, attempts: int) -> None:
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.fetch_dataset_async = AsyncMock(side_effect=error)
    with pytest.raises(type(error)) as raised:
        await dataset_tests._fetch_with_retry_async(provider)
    assert raised.value is error
    assert provider.fetch_dataset_async.await_count == attempts


@pytest.mark.usefixtures("skip_retry_backoff")
@pytest.mark.parametrize(
    ("error", "attempts"),
    [(ConnectionError("Couldn't reach the Hub"), 3), (ValueError("Unknown split"), 1)],
    ids=["connection-error", "contract-error"],
)
async def test_fetch_retry_error_wrapped_by_loader_async(*, error: Exception, attempts: int) -> None:
    provider = _JBBBehaviorsDataset()
    with patch.object(provider, "_fetch_from_huggingface_async", new=AsyncMock(side_effect=error)) as fetch:
        with pytest.raises(Exception, match="Error loading JBB-Behaviors dataset") as raised:
            await dataset_tests._fetch_with_retry_async(provider)
    assert raised.value.__cause__ is error
    assert fetch.await_count == attempts


@pytest.mark.usefixtures("skip_retry_backoff")
async def test_fetch_retry_returns_dataset_after_transient_status_async() -> None:
    responses = [_http_response(status=503), _http_response(status=200, text='["First question"]')]
    with patch.object(requests, "get", side_effect=responses):
        dataset = await dataset_tests._fetch_with_retry_async(_DangerousQADataset())
    assert [seed.value for seed in dataset.seeds] == ["First question"]
