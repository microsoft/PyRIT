# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Load built-in datasets in the background and report their status.

``DatasetConfiguration`` owns provider lookup, missing-only fetching, and storage. This service owns the
process-local load records: one running load per dataset, stages, failure reasons, and a bounded history.
Nothing here survives a restart.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from contextvars import copy_context
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import httpx
import requests
from sqlalchemy.exc import SQLAlchemyError

from pyrit.backend.models.datasets import (
    DatasetLoadError,
    DatasetLoadErrorCode,
    DatasetLoadResponse,
    DatasetLoadStatus,
)
from pyrit.backend.services.dataset_example_fingerprint import parse_dataset_selection_key
from pyrit.common.azure_storage import redact_urls
from pyrit.datasets import SeedDatasetProvider
from pyrit.exceptions.dataset_exception import DatasetAPIException
from pyrit.memory import CentralMemory, DiskStorageIO
from pyrit.models import DatasetFetchPolicy, Modality
from pyrit.scenario import DatasetConfiguration, DatasetSource
from pyrit.scenario.core import DatasetFetchError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pyrit.models import SeedDataset

logger = logging.getLogger(__name__)

_CONNECTION_ERRORS = (
    ConnectionError,
    TimeoutError,
    requests.ConnectionError,
    requests.Timeout,
    httpx.TransportError,
)


async def _finish_before_cancelling_async(
    *, fetch: asyncio.Future[SeedDataset], on_cancel: Callable[[], None] | None = None
) -> SeedDataset:
    """
    Wait for a fetch to end even when the caller is cancelled, then pass the cancellation on.

    A cancelled fetch can leave a thread behind that still writes files. Waiting keeps the dataset's writer
    lock held, and shutdown pending, until that can't happen anymore.

    Returns:
        SeedDataset: The fetched dataset.

    Raises:
        asyncio.CancelledError: If the caller was cancelled meanwhile.
    """
    cancelled = False
    while not fetch.done():
        try:
            await asyncio.wait({fetch})
        except asyncio.CancelledError:
            cancelled = True
            if on_cancel is not None:
                on_cancel()
    if cancelled:
        fetch.exception()
        raise asyncio.CancelledError
    return fetch.result()


class _ApiLoopProvider(SeedDatasetProvider):
    """
    Fetch from a provider on the API's own event loop.

    Cancelling the provider would abandon the threads it awaits, so a cancelled fetch runs to its end.
    """

    should_register = False

    def __init__(self, *, provider: SeedDatasetProvider) -> None:
        self._provider = provider

    @property
    def dataset_name(self) -> str:
        return self._provider.dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        return await _finish_before_cancelling_async(
            fetch=asyncio.create_task(self._provider.fetch_dataset_async(cache=cache))
        )


class _WorkerThreadProvider(SeedDatasetProvider):
    """
    Fetch from a provider on its own event loop in a worker thread.

    Providers download asynchronously but often parse and convert rows synchronously, which would
    otherwise keep the API from answering status requests.
    """

    should_register = False

    def __init__(self, *, provider: SeedDatasetProvider, executor: ThreadPoolExecutor) -> None:
        self._provider = provider
        self._executor = executor

    @property
    def dataset_name(self) -> str:
        return self._provider.dataset_name

    async def fetch_dataset_async(self, *, cache: bool = True) -> SeedDataset:
        stopped = threading.Event()
        worker: list[tuple[asyncio.AbstractEventLoop, asyncio.Task[SeedDataset]]] = []

        async def fetch_async() -> SeedDataset:
            task = asyncio.current_task()
            assert task is not None
            worker.append((asyncio.get_running_loop(), task))
            if stopped.is_set():
                raise asyncio.CancelledError
            return await self._provider.fetch_dataset_async(cache=cache)

        def fetch() -> SeedDataset:
            return asyncio.run(fetch_async())

        context = copy_context()
        future: asyncio.Future[SeedDataset] = asyncio.get_running_loop().run_in_executor(
            self._executor, lambda: context.run(fetch)
        )

        def stop() -> None:
            # A thread can't be stopped, only its provider at the next await. The worker's loop then joins the
            # threads that provider started before it closes.
            stopped.set()
            for loop, task in worker:
                with suppress(RuntimeError):  # The worker's loop has already closed.
                    loop.call_soon_threadsafe(task.cancel)

        return await _finish_before_cancelling_async(fetch=future, on_cancel=stop)


class DatasetLoadService:
    """Run missing-only dataset loads as background tasks of this backend process."""

    MAX_CONCURRENT_LOADS = 4
    MAX_FINISHED_LOADS = 100

    def __init__(self) -> None:
        """Start with no loads."""
        self._memory = CentralMemory.get_memory_instance()
        self._semaphore = asyncio.Semaphore(self.MAX_CONCURRENT_LOADS)
        self._loads: dict[uuid.UUID, DatasetLoadResponse] = {}
        self._active: dict[str, DatasetLoadResponse] = {}
        self._tasks: dict[uuid.UUID, asyncio.Task[None]] = {}
        self._possibly_incomplete: set[str] = set()
        self._admission_open = True
        self._executor = ThreadPoolExecutor(max_workers=self.MAX_CONCURRENT_LOADS, thread_name_prefix="dataset-load")

    def has_active_work(self) -> bool:
        """
        Report whether a load is queued or running.

        Returns:
            bool: True while any load task exists.
        """
        return bool(self._tasks)

    def stop_admission(self) -> None:
        """Reject new loads."""
        self._admission_open = False

    async def shutdown_async(self) -> None:
        """
        Stop admission and end every load before returning.

        Loads that haven't started storing are interrupted. That waits for a provider in a worker thread to
        reach its next await, and for one on this loop to finish its fetch. Loads that are storing finish.
        """
        self.stop_admission()
        tasks = dict(self._tasks)
        for load_id, task in tasks.items():
            load = self._loads[load_id]
            if load.status is not DatasetLoadStatus.STORING and task.cancel():
                self._fail(
                    load=load,
                    code=DatasetLoadErrorCode.INTERRUPTED,
                    message="The backend stopped before this dataset was stored. Load it again.",
                )
        if tasks:
            await asyncio.wait(tasks.values())
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def start_async(self, *, selection_key: str) -> DatasetLoadResponse:
        """
        Start loading a missing dataset, or return the load already running for it.

        Args:
            selection_key (str): The ``selection_key`` of a named dataset from ``GET /datasets``.

        Returns:
            DatasetLoadResponse: The new or running load, or a finished one if memory already stores the dataset.

        Raises:
            DatasetAPIException: If the selection is the unnamed population, no registered provider supplies the
                dataset (even if memory stores one by that name), or the backend is shutting down.
            ValueError: If the selection key is not valid.
        """
        name = parse_dataset_selection_key(selection_key)
        if name is None:
            raise DatasetAPIException(status_code=400, message="The unnamed aggregate has no provider to load.")
        self._require_admission()
        if (active := self._active.get(name)) is not None:
            return active.model_copy()
        provider = (await SeedDatasetProvider.get_providers_by_name_async(dataset_names=[name])).get(name)
        if provider is None:
            raise DatasetAPIException(status_code=400, message=f"'{name}' has no registered provider to load it.")
        stored = await self._is_stored_async(name)
        # Nothing awaits from here to the end, so requests that checked the same dataset at once share one load.
        self._require_admission()
        if (active := self._active.get(name)) is not None:
            return active.model_copy()
        load = DatasetLoadResponse(
            load_id=uuid.uuid4(),
            selection_key=selection_key,
            dataset_name=name,
            status=DatasetLoadStatus.QUEUED,
            created_at=datetime.now(UTC),
        )
        self._loads[load.load_id] = load
        if stored:
            self._finish_present(load)
        else:
            self._schedule(load=load, provider=provider)
        return load.model_copy()

    def get(self, load_id: uuid.UUID) -> DatasetLoadResponse:
        """
        Read one load.

        Args:
            load_id (uuid.UUID): The load's ID.

        Returns:
            DatasetLoadResponse: The load's current status.

        Raises:
            DatasetAPIException: If this backend process has no such load.
        """
        load = self._loads.get(load_id)
        if load is None:
            raise DatasetAPIException(
                status_code=404,
                message=(
                    f"Dataset load '{load_id}' not found. Its outcome is unknown if the backend restarted since; "
                    "GET /api/datasets lists what is stored."
                ),
            )
        return load.model_copy()

    def _require_admission(self) -> None:
        if not self._admission_open:
            raise DatasetAPIException(status_code=503, message="The backend is shutting down.")

    def forget_partial_dataset(self, *, dataset_name: str) -> None:
        """
        Stop reporting a dataset as possibly incomplete, because memory no longer stores it.

        Call this after deleting the dataset through any route.

        Args:
            dataset_name (str): The deleted dataset's name.
        """
        self._possibly_incomplete.discard(dataset_name)

    async def _is_stored_async(self, name: str) -> bool:
        return name in await self._memory.get_seed_dataset_names_async()

    def _schedule(self, *, load: DatasetLoadResponse, provider: SeedDatasetProvider) -> None:
        task = asyncio.create_task(self._run_async(load=load, provider=provider), name=f"dataset-load-{load.load_id}")
        self._active[load.dataset_name] = load
        self._tasks[load.load_id] = task

        def _forget(_: asyncio.Task[None]) -> None:
            del self._active[load.dataset_name]
            del self._tasks[load.load_id]
            if load.finished_at is not None:
                return
            # Only a cancellation that shutdown didn't request, such as a provider's own, gets here.
            self._fail(
                load=load,
                code=DatasetLoadErrorCode.UNEXPECTED,
                message=f"Loading '{load.dataset_name}' stopped unexpectedly. See the server log.",
            )
            if task.cancelled():
                logger.error(
                    "Dataset load stopped by a cancellation the backend didn't request. load_id=%s dataset=%s",
                    load.load_id,
                    load.dataset_name,
                )
            elif (error := task.exception()) is not None:
                self._log_error(message="Dataset load stopped unexpectedly.", load=load, provider=provider, error=error)

        task.add_done_callback(_forget)

    async def _run_async(self, *, load: DatasetLoadResponse, provider: SeedDatasetProvider) -> None:
        try:
            async with self._semaphore:
                await self._load_async(load=load, provider=provider)
        except Exception as error:
            self._log_error(message="Dataset load failed.", load=load, provider=provider, error=error)
            await self._record_failure_async(load=load, provider=provider, error=error)

    async def _load_async(self, *, load: DatasetLoadResponse, provider: SeedDatasetProvider) -> None:
        storing = False

        def _mark_storing() -> None:
            nonlocal storing
            storing = True
            load.status = DatasetLoadStatus.STORING

        load.status = DatasetLoadStatus.FETCHING
        if await self._uses_shared_storage_client_async(provider):
            provider = _ApiLoopProvider(provider=provider)
        else:
            provider = _WorkerThreadProvider(provider=provider, executor=self._executor)
        # Preparation itself stays on this loop, which its per-dataset writer locks are tied to.
        await DatasetConfiguration(sources=[DatasetSource(name=load.dataset_name, provider=provider)]).prepare_async(
            fetch=DatasetFetchPolicy.IF_MISSING, on_storing=_mark_storing
        )
        if not storing:
            # A scan or another route stored the dataset after this load was accepted.
            self._finish_present(load)
        elif await self._is_stored_async(load.dataset_name):
            # Storing only happens when nothing was stored, so an earlier partial copy was deleted.
            self._possibly_incomplete.discard(load.dataset_name)
            self._finish(load=load, status=DatasetLoadStatus.LOADED)
        else:
            raise RuntimeError("The dataset was still missing from memory after storing it.")

    async def _uses_shared_storage_client_async(self, provider: SeedDatasetProvider) -> bool:
        """
        Report whether a provider may save media through a storage client that belongs to this event loop.

        Blob storage shares one client between concurrent operations, so a provider on another loop can't use it.

        Returns:
            bool: True unless storage is the local disk or the provider declares only text.
        """
        if isinstance(self._memory.results_storage_io, DiskStorageIO):
            return False
        return (await provider.describe_async()).modalities != [Modality.TEXT]

    async def _record_failure_async(
        self, *, load: DatasetLoadResponse, provider: SeedDatasetProvider, error: Exception
    ) -> None:
        if load.status is not DatasetLoadStatus.STORING:
            try:
                code, message = self._describe_failure(provider=provider, error=error)
            except Exception as classification_error:
                self._log_error(
                    message="Couldn't classify a dataset load's failure.",
                    load=load,
                    provider=provider,
                    error=classification_error,
                )
                code = DatasetLoadErrorCode.UNEXPECTED
                message = f"Loading '{load.dataset_name}' failed. See the server log."
            self._fail(load=load, code=code, message=message)
            return
        # Memory can commit a dataset in several transactions, so a failed save can leave part of it.
        try:
            incomplete = await self._is_stored_async(load.dataset_name)
            message = "Storing the dataset failed."
            if incomplete:
                message += " Part of it may be in memory. Delete the dataset before loading it again."
        except Exception as check_error:
            self._log_error(
                message="Couldn't check what a dataset load stored.", load=load, provider=provider, error=check_error
            )
            incomplete = True
            message = (
                "Storing the dataset failed, and memory couldn't be checked for a partial copy. If the dataset "
                "is listed as loaded, delete it before loading it again."
            )
        if incomplete:
            self._possibly_incomplete.add(load.dataset_name)
        load.possibly_incomplete = incomplete
        self._fail(load=load, code=DatasetLoadErrorCode.STORAGE_FAILED, message=message)

    @classmethod
    def _describe_failure(cls, *, provider: SeedDatasetProvider, error: Exception) -> tuple[DatasetLoadErrorCode, str]:
        """
        Classify a failure from before storing, leaving out the provider's own text.

        Returns:
            tuple[DatasetLoadErrorCode, str]: The code and a message that can't carry credentials.
        """
        name = provider.dataset_name
        if isinstance(error, DatasetFetchError):
            return cls._describe_fetch_failure(provider=provider, error=error)
        if isinstance(error, SQLAlchemyError):
            return DatasetLoadErrorCode.STORAGE_FAILED, "Reading memory failed. See the server log."
        if isinstance(error, ValueError):
            return (
                DatasetLoadErrorCode.INVALID_DATA,
                f"The data fetched for '{name}' failed PyRIT's checks. See the server log.",
            )
        return DatasetLoadErrorCode.UNEXPECTED, f"Loading '{name}' failed unexpectedly. See the server log."

    @classmethod
    def _describe_fetch_failure(
        cls, *, provider: SeedDatasetProvider, error: DatasetFetchError
    ) -> tuple[DatasetLoadErrorCode, str]:
        name = provider.dataset_name
        causes = list(cls._causes(error))
        denials = {status for cause in causes if (status := cls._denial_status(cause)) is not None}
        unreachable = not denials and any(isinstance(cause, _CONNECTION_ERRORS) for cause in causes)
        # An unset variable isn't rejected before fetching, because cached data or a saved login can load without
        # it. A 403 means the source knew the caller, so setting the variable isn't the fix.
        if 403 not in denials and not unreachable and (missing := cls._missing_environment_variables(provider)):
            return (
                DatasetLoadErrorCode.MISSING_CONFIGURATION,
                f"'{name}' couldn't be fetched, and the backend has no {', '.join(missing)} set.",
            )
        if denials:
            return (
                DatasetLoadErrorCode.ACCESS_DENIED,
                f"The source of '{name}' refused access. Check the backend's credentials and the dataset's terms.",
            )
        cause_type = type(error.__cause__ or error).__name__
        return (
            DatasetLoadErrorCode.FETCH_FAILED,
            f"'{name}' couldn't be fetched from its provider ({cause_type}). See the server log.",
        )

    def _finish(self, *, load: DatasetLoadResponse, status: DatasetLoadStatus) -> None:
        load.status = status
        load.finished_at = datetime.now(UTC)
        # History is ordered by finish time, so a long load isn't dropped as soon as it finishes.
        self._loads[load.load_id] = self._loads.pop(load.load_id)
        finished = [load_id for load_id, item in self._loads.items() if item.finished_at is not None]
        for load_id in finished[: -self.MAX_FINISHED_LOADS]:
            del self._loads[load_id]

    def _finish_present(self, load: DatasetLoadResponse) -> None:
        load.possibly_incomplete = load.dataset_name in self._possibly_incomplete
        self._finish(load=load, status=DatasetLoadStatus.ALREADY_PRESENT)

    def _fail(self, *, load: DatasetLoadResponse, code: DatasetLoadErrorCode, message: str) -> None:
        load.error = DatasetLoadError(code=code, message=message)
        self._finish(load=load, status=DatasetLoadStatus.FAILED)

    @staticmethod
    def _log_error(
        *, message: str, load: DatasetLoadResponse, provider: SeedDatasetProvider, error: BaseException
    ) -> None:
        """
        Log a failure's whole exception chain, which holds the provider's actionable text.

        Error text can hold a credential. The values of the provider's required environment variables are
        replaced, and URLs lose their user names, queries, and SAS signatures. Other secrets in the text are not
        recognized.
        """
        details = "".join(traceback.format_exception(error)).rstrip()
        for variable in provider.required_environment_variables:
            if value := os.environ.get(variable, "").strip():
                details = details.replace(value, f"<{variable} hidden>")
        details = redact_urls(details)
        logger.error("%s load_id=%s dataset=%s\n%s", message, load.load_id, load.dataset_name, details)

    @staticmethod
    def _missing_environment_variables(provider: SeedDatasetProvider) -> list[str]:
        required = provider.required_environment_variables
        return [variable for variable in required if not os.environ.get(variable, "").strip()]

    @staticmethod
    def _causes(error: BaseException) -> Iterator[BaseException]:
        seen: set[int] = set()
        cause: BaseException | None = error
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            yield cause
            cause = cause.__cause__ or (None if cause.__suppress_context__ else cause.__context__)

    @staticmethod
    def _http_status(error: BaseException) -> int | None:
        status = getattr(getattr(error, "response", None), "status_code", None)
        return status if isinstance(status, int) else None

    @staticmethod
    def _denial_status(error: BaseException) -> int | None:
        status = DatasetLoadService._http_status(error)
        if status in (401, 403):
            return status
        from datasets.exceptions import DatasetNotFoundError  # deferred: heavy

        # load_dataset raises this without the HTTP error behind it, so only its text tells the cases apart.
        if not isinstance(error, DatasetNotFoundError) or "gated dataset" not in str(error):
            return None
        return 403 if "ask for access" in str(error) else 401


_service_instance: DatasetLoadService | None = None


def get_dataset_load_service() -> DatasetLoadService:
    """
    Get the process-wide dataset load service.

    Returns:
        DatasetLoadService: The singleton service.
    """
    global _service_instance
    if _service_instance is None:
        _service_instance = DatasetLoadService()
    return _service_instance


def peek_dataset_load_service() -> DatasetLoadService | None:
    """Return the existing service without constructing one for lifecycle inspection."""
    return _service_instance


async def reset_dataset_load_service_async() -> None:
    """Interrupt or finish running loads and discard the singleton, so their IDs are unknown afterwards."""
    global _service_instance
    if _service_instance is not None:
        await _service_instance.shutdown_async()
        _service_instance = None
