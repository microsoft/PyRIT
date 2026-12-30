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
from pyrit.datasets.seed_datasets.local import _GarakGlitchRepeatDataset
from pyrit.datasets.seed_datasets.remote import _DangerousQADataset, _JBBBehaviorsDataset
from pyrit.models import SeedDataset


async def _validate_dataset_async(dataset: SeedDataset) -> None:
    with patch.object(dataset_tests, "_fetch_with_retry_async", new=AsyncMock(return_value=dataset)):
        await dataset_tests.TestAllDatasets().test_fetch_dataset(
            name="GarakGlitch", provider_cls=_GarakGlitchRepeatDataset
        )


async def test_e2e_validation_accepts_a_packaged_dataset_async() -> None:
    await dataset_tests.TestAllDatasets().test_fetch_dataset(name="GarakGlitch", provider_cls=_GarakGlitchRepeatDataset)


@pytest.mark.parametrize(
    ("change", "error"),
    [({"value": ""}, "has no value"), ({"dataset_name": "unrelated_dataset"}, "dataset_name mismatch")],
)
async def test_e2e_validation_rejects_a_faulty_seed_async(change: dict[str, str], error: str) -> None:
    dataset = await _GarakGlitchRepeatDataset().fetch_dataset_async()
    dataset.seeds[-1] = dataset.seeds[-1].model_copy(update=change)
    with pytest.raises(AssertionError, match=error):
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
