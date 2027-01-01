# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import json
import logging
import threading
from asyncio import Task
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.async_utils import (
    TEST_WATCHDOG_SECONDS,
    drain_tasks_async,
    get_defined_tasks,
    wait_for_completion_async,
    wait_for_event_async,
)

from pyrit.exceptions import EmptyResponseException
from pyrit.models import (
    Message,
    MessagePiece,
    ReasoningContentMetadata,
    TokenUsage,
)
from pyrit.prompt_target import HuggingFaceChatTarget, TargetCapabilities, TargetConfiguration

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from concurrent.futures import Future
    from types import CoroutineType


def is_torch_installed():
    try:
        import torch  # type: ignore[ty:import-not-found]  # noqa: F401

        return True
    except ModuleNotFoundError:
        return False


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
async def test_send_cancellation_does_not_cancel_shared_model_load(patch_central_database):
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    load_started = asyncio.Event()
    load_release = asyncio.Event()

    async def load_model_async() -> None:
        load_started.set()
        await load_release.wait()

    shared_load = asyncio.ensure_future(load_model_async())
    target.load_model_and_tokenizer_task = shared_load
    wait_task = asyncio.ensure_future(target._wait_for_model_and_tokenizer_async())
    try:
        await wait_for_event_async(event=load_started, tasks=[shared_load])
        if shared_load.done():
            shared_load.result()
            pytest.fail("Shared model loading completed before its release gate opened")
        wait_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_task
        assert not shared_load.cancelled()
    finally:
        load_release.set()
        if not wait_task.done():
            wait_task.cancel()
        await drain_tasks_async(wait_task, shared_load)
    shared_load.result()
    await target._wait_for_model_and_tokenizer_async()


# Fixture to mock get_required_value
@pytest.fixture(autouse=True)
def mock_get_required_value(request):
    if request.node.name != "test_init_with_no_token_var_raises":
        with patch(
            "pyrit.prompt_target.hugging_face.hugging_face_chat_target.default_values.get_required_value",
            return_value="dummy_token",
        ):
            yield
    else:
        # Do not apply the mock for this test
        yield


# Fixture to mock os.path.exists to prevent file system access
@pytest.fixture(autouse=True)
def mock_os_path_exists():
    with patch("os.path.exists", return_value=True):
        yield


# Mock torch.cuda.is_available to prevent CUDA-related errors during testing
@pytest.fixture(autouse=True)
def mock_torch_cuda_is_available():
    with patch("torch.cuda.is_available", return_value=False):
        yield


# Mock the AutoTokenizer and AutoModelForCausalLM to prevent actual model loading
@pytest.fixture(autouse=True)
def mock_transformers():
    with patch("transformers.AutoTokenizer.from_pretrained") as mock_tokenizer_from_pretrained:
        mock_tokenizer = MagicMock()
        mock_tokenizer.chat_template = MagicMock()
        mock_tokenizer.response_template = None
        tokenized_chat_mock = MagicMock()
        tokenized_chat_mock.to.return_value = tokenized_chat_mock

        mock_tokenizer.apply_chat_template.return_value = tokenized_chat_mock
        mock_tokenizer.decode.return_value = "Assistant's response"
        mock_tokenizer.convert_ids_to_tokens.side_effect = lambda token_ids: [str(token_id) for token_id in token_ids]
        mock_tokenizer_from_pretrained.return_value = mock_tokenizer

        with patch("transformers.AutoModelForCausalLM.from_pretrained") as mock_model_from_pretrained:
            mock_model = MagicMock()
            mock_model.generate.return_value = [[101, 102, 103]]
            mock_model_from_pretrained.return_value = mock_model

            yield mock_tokenizer_from_pretrained, mock_model_from_pretrained


# Mock PretrainedConfig.from_pretrained to prevent actual configuration loading
@pytest.fixture(autouse=True)
def mock_pretrained_config():
    with patch("transformers.PretrainedConfig.from_pretrained", return_value=MagicMock()):
        yield


class AwaitableTask(AsyncMock):
    """Mock that can be awaited and acts like an asyncio.Task"""

    def __await__(self):
        # Return a completed future-like object
        async def _await():
            return None

        return _await().__await__()


@pytest.fixture(autouse=True)
def mock_create_task():
    create_task = asyncio.create_task

    def _close_coroutine(coroutine: CoroutineType[Any, Any, Any]) -> AwaitableTask | Task[Any]:
        if coroutine.cr_code is not HuggingFaceChatTarget.load_model_and_tokenizer_async.__code__:
            return create_task(coroutine)
        coroutine.close()
        return AwaitableTask(spec=Task)

    with patch("asyncio.create_task") as mock_task:
        mock_task.side_effect = _close_coroutine
        yield mock_task


@pytest.fixture(autouse=True)
def mock_download_specific_files_async():
    with patch(
        "pyrit.common.download_hf_model.download_specific_files_async",
        new_callable=AsyncMock,
    ) as mock:
        yield mock


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
def test_init_with_no_token_var_raises(monkeypatch, patch_central_database):
    # Ensure the environment variable is unset
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)

    with pytest.raises(ValueError) as excinfo:
        HuggingFaceChatTarget(model_id="test_model", use_cuda=False, hf_access_token=None)

    assert "Environment variable HUGGINGFACE_TOKEN is required" in str(excinfo.value)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
async def test_hf_initialization(patch_central_database, mock_download_specific_files_async):
    # Test the initialization without loading the actual models
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    assert hf_chat.model_id == "test_model"
    assert not hf_chat.use_cuda
    assert hf_chat.device == "cpu"

    await hf_chat.load_model_and_tokenizer_async()
    assert hf_chat.model is not None
    assert hf_chat.tokenizer is not None
    mock_download_specific_files_async.assert_awaited_once()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
async def test_hf_initialization_with_necessary_files(patch_central_database, mock_download_specific_files_async):
    HuggingFaceChatTarget.disable_cache()
    try:
        hf_chat = HuggingFaceChatTarget(
            model_id="test_model_necessary_files", use_cuda=False, necessary_files=["config.json", "tokenizer.json"]
        )
        await hf_chat.load_model_and_tokenizer_async()
        mock_download_specific_files_async.assert_awaited_once()
        args = mock_download_specific_files_async.await_args.args
        assert args[1] == ["config.json", "tokenizer.json"]
    finally:
        HuggingFaceChatTarget.enable_cache()


@pytest.fixture
def uncached_model() -> Iterator[None]:
    """Give each test its own model mock instead of the class-level cache shared across tests."""
    HuggingFaceChatTarget.disable_cache()
    try:
        yield
    finally:
        HuggingFaceChatTarget.enable_cache()


@pytest.fixture
def fresh_model_cache() -> Iterator[None]:
    with (
        patch.object(HuggingFaceChatTarget, "_cache_enabled", True),
        patch.object(HuggingFaceChatTarget, "_cached_model", None),
        patch.object(HuggingFaceChatTarget, "_cached_tokenizer", None),
        patch.object(HuggingFaceChatTarget, "_cached_model_id", None),
        patch.object(HuggingFaceChatTarget, "_cached_load_options", None),
    ):
        yield


@pytest.fixture(autouse=True)
def generation_executor() -> Iterator[ThreadPoolExecutor]:
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-huggingface") as executor,
        patch.object(HuggingFaceChatTarget, "_generation_executor", executor),
    ):
        yield executor


@pytest.fixture
def generation_submissions(
    generation_executor: ThreadPoolExecutor,
) -> Iterator[tuple[list[Future[Any]], asyncio.Event]]:
    submissions: list[Future[Any]] = []
    submitted = asyncio.Event()
    submit = generation_executor.submit

    def observe_submission(operation: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        future = submit(operation, *args, **kwargs)
        submissions.append(future)
        submitted.set()
        return future

    with patch.object(generation_executor, "submit", side_effect=observe_submission):
        yield submissions, submitted


def _user_message(text: str) -> Message:
    piece = MessagePiece(role="user", original_value=text, converted_value=text, converted_value_data_type="text")
    return Message(message_pieces=[piece])


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_generate_keeps_event_loop_schedulable() -> None:
    """Generation must run off the event loop so other tasks keep running while the model works."""
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await hf_chat.load_model_and_tokenizer_async()

    loop = asyncio.get_running_loop()
    loop_thread_id = threading.get_ident()
    generate_started = asyncio.Event()
    generate_release = threading.Event()

    def _blocking_generate(**kwargs: Any) -> list[list[int]]:
        if threading.get_ident() == loop_thread_id:
            raise AssertionError("generate() ran on the event loop thread")
        loop.call_soon_threadsafe(generate_started.set)
        # Only a task on the event loop releases this, so it is set only while the loop keeps running.
        assert generate_release.wait(timeout=TEST_WATCHDOG_SECONDS)
        return [[101, 102, 103]]

    hf_chat.model.generate.side_effect = _blocking_generate
    send_task = asyncio.ensure_future(hf_chat.send_prompt_async(message=_user_message("Hello")))
    try:
        await wait_for_event_async(event=generate_started, tasks=[send_task])
        probe_result = await asyncio.wait_for(asyncio.sleep(0, result="probe-completed"), timeout=TEST_WATCHDOG_SECONDS)
        assert probe_result == "probe-completed"
        assert not send_task.done()
    finally:
        generate_release.set()
        await drain_tasks_async(send_task)

    response = send_task.result()
    assert response[0].message_pieces[0].original_value == "Assistant's response"


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "fresh_model_cache")
async def test_concurrent_sends_generate_one_at_a_time(
    generation_submissions: tuple[list[Future[Any]], asyncio.Event],
) -> None:
    """Moving generation to worker threads must not let two calls run the shared model at once."""
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await hf_chat.load_model_and_tokenizer_async()
    second_target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await second_target.load_model_and_tokenizer_async()
    assert second_target.model is hf_chat.model

    loop = asyncio.get_running_loop()
    active = 0
    max_active = 0
    counter_lock = threading.Lock()
    first_started = asyncio.Event()
    release_first = threading.Event()
    submissions, submitted = generation_submissions

    def _tracking_generate(**kwargs: Any) -> list[list[int]]:
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
            is_first = hf_chat.model.generate.call_count == 1
        if is_first:
            loop.call_soon_threadsafe(first_started.set)
            assert release_first.wait(timeout=TEST_WATCHDOG_SECONDS)
        with counter_lock:
            active -= 1
        return [[101, 102, 103]]

    hf_chat.model.generate.side_effect = _tracking_generate
    sends = [asyncio.ensure_future(hf_chat.send_prompt_async(message=_user_message("Hello")))]
    try:
        await wait_for_event_async(event=first_started, tasks=sends)
        submitted.clear()
        sends.append(asyncio.ensure_future(second_target.send_prompt_async(message=_user_message("Hello again"))))
        await wait_for_event_async(event=submitted, tasks=sends)
        assert len(submissions) == 2
        assert not submissions[1].running()
        assert not submissions[1].done()
    finally:
        release_first.set()
        await drain_tasks_async(*sends)

    assert [task.result()[0].message_pieces[0].original_value for task in sends] == ["Assistant's response"] * 2
    assert hf_chat.model.generate.call_count == 2
    assert max_active == 1


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_cancelled_queued_send_never_generates(
    generation_submissions: tuple[list[Future[Any]], asyncio.Event],
) -> None:
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await target.load_model_and_tokenizer_async()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    submissions, submitted = generation_submissions

    def blocking_generate(**kwargs: Any) -> list[list[int]]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=TEST_WATCHDOG_SECONDS)
        return [[101, 102, 103]]

    target.model.generate.side_effect = blocking_generate
    sends = [asyncio.ensure_future(target.send_prompt_async(message=_user_message("A")))]
    try:
        await wait_for_event_async(event=started, tasks=sends)
        submitted.clear()
        sends.append(asyncio.ensure_future(target.send_prompt_async(message=_user_message("B"))))
        await wait_for_event_async(event=submitted, tasks=sends)
        assert len(submissions) == 2
        assert not submissions[1].running()
        sends[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_for_completion_async(future=sends[1])
        assert submissions[1].cancelled()
        assert target.model.generate.call_count == 1
        submitted.clear()
        sends.append(asyncio.ensure_future(target.send_prompt_async(message=_user_message("C"))))
        await wait_for_event_async(event=submitted, tasks=[sends[0], sends[2]])
    finally:
        release.set()
        await drain_tasks_async(*sends)

    assert sends[0].result()[0].get_piece().original_value == "Assistant's response"
    assert sends[2].result()[0].get_piece().original_value == "Assistant's response"
    assert target.model.generate.call_count == 2


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize("worker_fails", [False, True])
@pytest.mark.parametrize("cancel_twice", [False, True])
async def test_cancelled_active_send_drains_generation(
    *,
    generation_submissions: tuple[list[Future[Any]], asyncio.Event],
    worker_fails: bool,
    cancel_twice: bool,
) -> None:
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await target.load_model_and_tokenizer_async()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    cancel_attempted = asyncio.Event()
    release = threading.Event()
    failure = RuntimeError("generation failed during cancellation")
    submissions, _ = generation_submissions

    def blocking_generate(**kwargs: Any) -> list[list[int]]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=TEST_WATCHDOG_SECONDS)
        if worker_fails:
            raise failure
        return [[101, 102, 103]]

    target.model.generate.side_effect = blocking_generate
    send = asyncio.ensure_future(target.send_prompt_async(message=_user_message("Hello")))
    try:
        await wait_for_event_async(event=started, tasks=[send])
        cancel = submissions[0].cancel

        def observe_cancel() -> bool:
            cancel_attempted.set()
            return cancel()

        with patch.object(submissions[0], "cancel", side_effect=observe_cancel):
            send.cancel("stop generation")
            await wait_for_event_async(event=cancel_attempted, tasks=[send])
            assert not send.done()
            assert not submissions[0].done()
            if cancel_twice:
                send.cancel("stop again")
                await asyncio.sleep(0)
                assert not send.done()
            release.set()
            with pytest.raises(asyncio.CancelledError, match="stop generation") as error:
                await wait_for_completion_async(future=send)
            assert error.value.__cause__ is (failure if worker_fails else None)
            assert submissions[0].done()
            assert not submissions[0].cancelled()
    finally:
        release.set()
        await drain_tasks_async(send)

    target.model.generate.side_effect = None
    target.model.generate.return_value = [[101, 102, 103]]
    response = await target.send_prompt_async(message=_user_message("After cancellation"))
    assert response[0].get_piece().original_value == "Assistant's response"


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_model_device_safeguard_runs_before_generation_off_loop() -> None:
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await target.load_model_and_tokenizer_async()
    loop_thread_id = threading.get_ident()
    operations: list[str] = []

    def place_model(device: str) -> None:
        assert device == target.device
        assert threading.get_ident() != loop_thread_id
        operations.append("to")

    def generate(**kwargs: Any) -> list[list[int]]:
        assert threading.get_ident() != loop_thread_id
        operations.append("generate")
        return [[101, 102, 103]]

    target.model.to.side_effect = place_model
    target.model.generate.side_effect = generate
    response = await target.send_prompt_async(message=_user_message("Hello"))
    assert response[0].get_piece().original_value == "Assistant's response"
    assert operations == ["to", "generate"]


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize("use_cuda", [False, True])
async def test_model_placed_by_device_map_is_not_moved_async(
    *, use_cuda: bool, mock_transformers: tuple[MagicMock, MagicMock]
) -> None:
    """A device_map has already placed the model, possibly across GPUs or partly offloaded to
    CPU or disk. Moving it to a single device undoes that, and transformers raises for a model
    with offloaded modules, so neither loading nor generation may move it."""
    loaded_model = mock_transformers[1].return_value
    loaded_model.to.side_effect = RuntimeError("You can't move a model that has some modules offloaded to cpu or disk.")

    with patch("torch.cuda.is_available", return_value=use_cuda):
        target = HuggingFaceChatTarget(model_id="test_model", use_cuda=use_cuda, device_map="auto")
        await target.load_model_and_tokenizer_async()
        assert target.model is loaded_model
        response = await target.send_prompt_async(message=_user_message("Hello"))

    assert response[0].get_piece().original_value == "Assistant's response"
    loaded_model.to.assert_not_called()
    loaded_model.generate.assert_called_once()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize("use_cuda", [False, True])
async def test_model_without_device_map_is_moved_on_load_async(
    *, use_cuda: bool, mock_transformers: tuple[MagicMock, MagicMock]
) -> None:
    loaded_model = mock_transformers[1].return_value

    with patch("torch.cuda.is_available", return_value=use_cuda):
        target = HuggingFaceChatTarget(model_id="test_model", use_cuda=use_cuda, device_map=None)
        await target.load_model_and_tokenizer_async()

    loaded_model.to.assert_called_once()
    assert loaded_model.to.call_args.args[0] == target.device
    assert target.model is loaded_model.to.return_value


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "fresh_model_cache")
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    ("device_map", "model_device", "use_cuda"),
    [(None, "cpu", False), ("cpu", "cpu", True), ("auto", "cuda:1", False), ("auto", "meta", True)],
)
async def test_inputs_follow_model_placement_async(
    *, device_map: str | None, model_device: str, use_cuda: bool, cached: bool
) -> None:
    import torch

    with patch("torch.cuda.is_available", return_value=use_cuda):
        target = HuggingFaceChatTarget(model_id="test_model", use_cuda=use_cuda, device_map=device_map)
        await target.load_model_and_tokenizer_async()
        target.model.device = torch.device(model_device)
        if cached:
            original_model = target.model
            target = HuggingFaceChatTarget(model_id="test_model", use_cuda=use_cuda, device_map=device_map)
            await target.load_model_and_tokenizer_async()
            assert target.model is original_model

        inputs = target.tokenizer.apply_chat_template.return_value
        response = await target.send_prompt_async(message=_user_message("Hello"))

    assert response[0].get_piece().original_value == "Assistant's response"
    if model_device == "meta":
        inputs.to.assert_not_called()
    else:
        inputs.to.assert_called_once()
        expected_device = torch.device(model_device) if device_map else target.device
        assert inputs.to.call_args.args[0] == expected_device


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_generation_does_not_occupy_default_executor(
    generation_submissions: tuple[list[Future[Any]], asyncio.Event],
) -> None:
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await target.load_model_and_tokenizer_async()
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    started = asyncio.Event()
    release = threading.Event()
    submissions, submitted = generation_submissions

    def blocking_generate(**kwargs: Any) -> list[list[int]]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=TEST_WATCHDOG_SECONDS)
        return [[101, 102, 103]]

    target.model.generate.side_effect = blocking_generate
    sends = [asyncio.ensure_future(target.send_prompt_async(message=_user_message("A")))]
    probe: asyncio.Task[str] | None = None
    try:
        await wait_for_event_async(event=started, tasks=sends)
        submitted.clear()
        sends.append(asyncio.ensure_future(target.send_prompt_async(message=_user_message("B"))))
        await wait_for_event_async(event=submitted, tasks=sends)
        assert len(submissions) == 2
        probe = asyncio.ensure_future(asyncio.to_thread(lambda: "default executor available"))
        assert await wait_for_completion_async(future=probe) == "default executor available"
        assert not sends[0].done()
        assert not sends[1].done()
    finally:
        release.set()
        await drain_tasks_async(*sends, *get_defined_tasks(probe))
    assert all(send.result()[0].get_piece().original_value == "Assistant's response" for send in sends)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize("failure_phase", ["to", "generate"])
async def test_generation_worker_failure_allows_next_send(failure_phase: str) -> None:
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await target.load_model_and_tokenizer_async()
    failure = RuntimeError(f"{failure_phase} failed")
    getattr(target.model, failure_phase).side_effect = [failure, [[101, 102, 103]]]

    with pytest.raises(RuntimeError, match=f"{failure_phase} failed") as error:
        await target.send_prompt_async(message=_user_message("Hello"))
    assert error.value is failure
    response = await target.send_prompt_async(message=_user_message("Try again"))
    assert response[0].get_piece().original_value == "Assistant's response"


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_is_model_id_valid_true():
    # Simulate valid model ID
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    # Await the background task to prevent warnings
    await hf_chat.load_model_and_tokenizer_task
    assert hf_chat.is_model_id_valid()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_is_model_id_valid_false():
    # Simulate invalid model ID by causing an exception
    with patch("transformers.PretrainedConfig.from_pretrained", side_effect=Exception("Invalid model")):
        hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
        # Await the background task to prevent warnings
        await hf_chat.load_model_and_tokenizer_task
        assert not hf_chat.is_model_id_valid()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_load_model_and_tokenizer():
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await hf_chat.load_model_and_tokenizer_async()
    assert hf_chat.model is not None
    assert hf_chat.tokenizer is not None


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.timeout(4 * TEST_WATCHDOG_SECONDS)
async def test_load_model_and_tokenizer_keeps_event_loop_schedulable(patch_central_database) -> None:
    """The blocking `transformers` import/model load must run off the event loop.

    `_load_from_path` is patched to block a real OS thread (via `threading.Event`) rather than
    sleeping, so if it ran directly on the event loop this test would deadlock/timeout instead of
    merely running slow -- a deterministic failure signal rather than a flaky timing assertion.
    """
    HuggingFaceChatTarget.disable_cache()
    try:
        hf_chat = HuggingFaceChatTarget(model_id="test_model_event_loop_probe", use_cuda=False)

        loop = asyncio.get_running_loop()
        load_started = asyncio.Event()
        load_release = threading.Event()

        def _blocking_load(path: str, **kwargs: Any) -> None:
            loop.call_soon_threadsafe(load_started.set)
            load_release.wait()
            hf_chat.tokenizer = MagicMock()
            hf_chat.model = MagicMock()
            hf_chat.model.to.return_value = hf_chat.model

        with patch.object(hf_chat, "_load_from_path", side_effect=_blocking_load) as mock_load_from_path:
            load_task = asyncio.ensure_future(hf_chat.load_model_and_tokenizer_async())

            try:
                await wait_for_event_async(event=load_started, tasks=[load_task])
                if load_task.done():
                    load_task.result()
                    pytest.fail("Model loading completed before the worker was released")

                probe_result = await asyncio.wait_for(
                    asyncio.sleep(0, result="probe-completed"), timeout=TEST_WATCHDOG_SECONDS
                )
                assert probe_result == "probe-completed"
                assert not load_task.done()
            finally:
                load_release.set()
                await drain_tasks_async(load_task)
            load_task.result()

        mock_load_from_path.assert_called_once()
        assert hf_chat.model is not None
        assert hf_chat.tokenizer is not None
    finally:
        HuggingFaceChatTarget.enable_cache()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.timeout(4 * TEST_WATCHDOG_SECONDS)
@pytest.mark.parametrize(
    ("failure", "cancel_during_drain"),
    [(AssertionError, False), (TimeoutError, False), (asyncio.CancelledError, False), (asyncio.CancelledError, True)],
)
async def test_model_load_drains_worker_on_early_failure(
    *, patch_central_database: Any, failure: type[BaseException], cancel_during_drain: bool
) -> None:
    observe = wait_for_event_async
    drain = drain_tasks_async
    pending = asyncio.all_tasks()

    async def fail_after_readiness_async(*, event: asyncio.Event, tasks: list[asyncio.Task[None]]) -> None:
        await observe(event=event, tasks=tasks)
        raise failure("injected failure after worker readiness")

    async def interrupt_drain_async(*tasks: asyncio.Task[None]) -> None:
        if cancel_during_drain:
            task = asyncio.current_task()
            assert task is not None
            asyncio.get_running_loop().call_soon(task.cancel, "cleanup cancellation")
        await drain(*tasks)

    with (
        patch(f"{__name__}.wait_for_event_async", side_effect=fail_after_readiness_async),
        patch(f"{__name__}.drain_tasks_async", side_effect=interrupt_drain_async),
    ):
        with pytest.raises(failure, match="injected failure"):
            await test_load_model_and_tokenizer_keeps_event_loop_schedulable(patch_central_database)

    assert HuggingFaceChatTarget._cache_enabled
    assert asyncio.all_tasks() == pending


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.timeout(4 * TEST_WATCHDOG_SECONDS)
async def test_model_load_reports_failure_before_readiness(
    *, patch_central_database: Any, mock_download_specific_files_async: AsyncMock
) -> None:
    pending = asyncio.all_tasks()
    failure = RuntimeError("download failed before readiness")
    mock_download_specific_files_async.side_effect = failure

    with pytest.raises(RuntimeError, match="download failed before readiness") as error:
        await test_load_model_and_tokenizer_keeps_event_loop_schedulable(patch_central_database)

    assert error.value is failure
    assert HuggingFaceChatTarget._cache_enabled
    assert asyncio.all_tasks() == pending


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_send_prompt_async():
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await hf_chat.load_model_and_tokenizer_async()

    message_piece = MessagePiece(
        role="user",
        original_value="Hello, how are you?",
        converted_value="Hello, how are you?",
        converted_value_data_type="text",
    )
    message = Message(message_pieces=[message_piece])

    # Use await to handle the asynchronous call
    response = await hf_chat.send_prompt_async(message=message)  # type: ignore[arg-type]

    # Access the response text via message_pieces
    assert len(response) == 1
    assert response[0].message_pieces[0].original_value == "Assistant's response"


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_missing_chat_template_error():
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await hf_chat.load_model_and_tokenizer_async()
    hf_chat.tokenizer.chat_template = None  # type: ignore[ty:invalid-assignment]

    message_piece = MessagePiece(
        role="user",
        original_value="Hello, how are you?",
        converted_value="Hello, how are you?",
        converted_value_data_type="text",
    )
    message = Message(message_pieces=[message_piece])

    with pytest.raises(ValueError) as excinfo:
        # Use await to handle the asynchronous call
        await hf_chat.send_prompt_async(message=message)

    assert "Tokenizer does not have a chat template" in str(excinfo.value)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_invalid_prompt_request_validation():
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    # Await the background task to prevent warnings
    await hf_chat.load_model_and_tokenizer_task

    # Create an invalid message with multiple message pieces
    message_piece1 = MessagePiece(
        role="user",
        original_value="First piece",
        converted_value="First piece",
        converted_value_data_type="text",
        conversation_id="123",
    )
    message_piece2 = MessagePiece(
        role="user",
        original_value="Second piece",
        converted_value="Second piece",
        converted_value_data_type="text",
        conversation_id="123",
    )
    message = Message(message_pieces=[message_piece1, message_piece2])

    with pytest.raises(ValueError) as excinfo:
        hf_chat._validate_request(normalized_conversation=[message])

    assert "This target only supports a single message piece." in str(excinfo.value)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_load_with_missing_files():
    hf_chat = HuggingFaceChatTarget(model_id="test_model", use_cuda=False, necessary_files=["file1", "file2"])
    await hf_chat.load_model_and_tokenizer_async()

    assert hf_chat.model is not None
    assert hf_chat.tokenizer is not None


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
def test_enable_disable_cache():
    # Test enabling cache
    HuggingFaceChatTarget.enable_cache()
    assert HuggingFaceChatTarget._cache_enabled

    # Test disabling cache
    HuggingFaceChatTarget.disable_cache()
    assert not HuggingFaceChatTarget._cache_enabled
    assert HuggingFaceChatTarget._cached_model is None
    assert HuggingFaceChatTarget._cached_tokenizer is None
    assert HuggingFaceChatTarget._cached_model_id is None
    assert HuggingFaceChatTarget._cached_load_options is None


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_load_model_with_model_path():
    """Test loading a model from a local directory (`model_path`)."""
    model_path = "./mock_local_model_path"
    hf_chat = HuggingFaceChatTarget(model_path=model_path, use_cuda=False, trust_remote_code=False)
    await hf_chat.load_model_and_tokenizer_async()
    assert hf_chat.model is not None
    assert hf_chat.tokenizer is not None


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_load_model_with_trust_remote_code():
    """Test loading a remote model requiring `trust_remote_code=True`."""
    model_id = "mock_remote_model"
    hf_chat = HuggingFaceChatTarget(model_id=model_id, use_cuda=False, trust_remote_code=True)
    await hf_chat.load_model_and_tokenizer_async()
    assert hf_chat.model is not None
    assert hf_chat.tokenizer is not None


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_init_with_both_model_id_and_model_path_raises():
    """Ensure providing both `model_id` and `model_path` raises an error."""
    with pytest.raises(ValueError) as excinfo:
        HuggingFaceChatTarget(model_id="test_model", model_path="./mock_local_model_path", use_cuda=False)
    assert "Provide only one of `model_id` or `model_path`, not both." in str(excinfo.value)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_load_model_without_model_id_or_path():
    """Ensure initializing without `model_id` or `model_path` raises an error."""
    with pytest.raises(ValueError) as excinfo:
        HuggingFaceChatTarget(use_cuda=False)
    assert "Either `model_id` or `model_path` must be provided." in str(excinfo.value)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_optional_kwargs_args_passed_when_loading_model(mock_transformers):
    """Test loading a model from a local directory (`model_path`) with optional keyword arguments."""
    mock_tokenizer_from_pretrained, mock_model_from_pretrained = mock_transformers
    hf_chat = HuggingFaceChatTarget(
        model_path="./mock_local_model_path",
        use_cuda=False,
        device_map="auto",
        torch_dtype="float16",
        attn_implementation="flash_attention_2",
    )
    await hf_chat.load_model_and_tokenizer_async()
    # Assert that from_pretrained was called with expected kwargs
    assert mock_model_from_pretrained.called
    call_args = mock_model_from_pretrained.call_args[1]  # Get the kwargs of the most recent call
    assert call_args.get("device_map") == "auto"
    assert call_args.get("torch_dtype") == "float16"
    assert call_args.get("attn_implementation") == "flash_attention_2"


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "fresh_model_cache")
@pytest.mark.parametrize(
    "load_option",
    [
        {"torch_dtype": "bfloat16"},
        {"device_map": "auto"},
        {"attn_implementation": "sdpa"},
        {"trust_remote_code": True},
    ],
)
async def test_cached_model_is_not_reused_with_different_load_options_async(
    mock_transformers: tuple[MagicMock, MagicMock], load_option: dict[str, Any]
) -> None:
    _, mock_model_from_pretrained = mock_transformers
    mock_model_from_pretrained.side_effect = lambda *args, **kwargs: MagicMock()
    first = HuggingFaceChatTarget(model_path="./mock_local_model_path", use_cuda=False)
    await first.load_model_and_tokenizer_async()

    second = HuggingFaceChatTarget(model_path="./mock_local_model_path", use_cuda=False, **load_option)
    await second.load_model_and_tokenizer_async()

    assert mock_model_from_pretrained.call_count == 2
    assert second.model is not first.model
    option_name, option_value = next(iter(load_option.items()))
    assert mock_model_from_pretrained.call_args.kwargs[option_name] == option_value


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "fresh_model_cache")
async def test_cached_model_is_reused_with_same_load_options_async(
    mock_transformers: tuple[MagicMock, MagicMock],
) -> None:
    _, mock_model_from_pretrained = mock_transformers
    mock_model_from_pretrained.side_effect = lambda *args, **kwargs: MagicMock()
    first = HuggingFaceChatTarget(model_path="./mock_local_model_path", use_cuda=False, torch_dtype="bfloat16")
    await first.load_model_and_tokenizer_async()

    second = HuggingFaceChatTarget(model_path="./mock_local_model_path", use_cuda=False, torch_dtype="bfloat16")
    await second.load_model_and_tokenizer_async()

    assert mock_model_from_pretrained.call_count == 1
    assert second.model is first.model


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
async def test_hugging_face_chat_sets_endpoint_and_rate_limit(patch_central_database):
    target = HuggingFaceChatTarget(
        model_id="test_model",
        use_cuda=False,
        max_requests_per_minute=30,
    )
    # Await the background task to prevent warnings
    await target.load_model_and_tokenizer_task
    identifier = target.get_identifier()
    # HuggingFaceChatTarget doesn't set an endpoint (it's local), so it should be empty
    assert not identifier.params.get("endpoint")
    assert target._max_requests_per_minute == 30


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_identifier_includes_generation_params():
    """New generation params (top_k, do_sample, repetition_penalty, random_seed) appear in the identifier."""
    target = HuggingFaceChatTarget(
        model_id="test_model",
        use_cuda=False,
        top_k=40,
        do_sample=True,
        repetition_penalty=1.2,
        random_seed=42,
        temperature=0.7,
    )
    identifier = target.get_identifier()
    assert identifier.params["top_k"] == 40
    assert identifier.params["do_sample"] is True
    assert identifier.params["repetition_penalty"] == 1.2
    assert identifier.params["random_seed"] == 42
    assert identifier.params["temperature"] == 0.7


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_identifier_excludes_none_generation_params():
    """None-valued generation params are excluded from the identifier (backward compatibility)."""
    target = HuggingFaceChatTarget(
        model_id="test_model",
        use_cuda=False,
    )
    identifier = target.get_identifier()
    assert "top_k" not in identifier.params
    assert "do_sample" not in identifier.params
    assert "repetition_penalty" not in identifier.params
    assert "random_seed" not in identifier.params
    assert "response_template" not in identifier.params


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_generate_passes_new_params():
    """Verify top_k, do_sample, repetition_penalty are forwarded to model.generate()."""
    target = HuggingFaceChatTarget(
        model_id="test_model",
        use_cuda=False,
        top_k=40,
        do_sample=True,
        repetition_penalty=1.2,
    )
    await target.load_model_and_tokenizer_async()

    message_piece = MessagePiece(
        role="user",
        original_value="test prompt",
        converted_value="test prompt",
        converted_value_data_type="text",
    )
    message = Message(message_pieces=[message_piece])
    await target.send_prompt_async(message=message)

    call_kwargs = target.model.generate.call_args[1]
    assert call_kwargs["top_k"] == 40
    assert call_kwargs["do_sample"] is True
    assert call_kwargs["repetition_penalty"] == 1.2


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_generate_omits_none_params():
    """When optional params are None, they should not be passed to model.generate()."""
    target = HuggingFaceChatTarget(
        model_id="test_model",
        use_cuda=False,
    )
    await target.load_model_and_tokenizer_async()

    message_piece = MessagePiece(
        role="user",
        original_value="test prompt",
        converted_value="test prompt",
        converted_value_data_type="text",
    )
    message = Message(message_pieces=[message_piece])
    await target.send_prompt_async(message=message)

    call_kwargs = target.model.generate.call_args[1]
    assert "top_k" not in call_kwargs
    assert "do_sample" not in call_kwargs
    assert "repetition_penalty" not in call_kwargs


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_random_seed_calls_manual_seed_at_init():
    """When random_seed is set, torch.manual_seed is called during construction."""
    with patch("torch.manual_seed") as mock_manual_seed:
        HuggingFaceChatTarget(
            model_id="test_model",
            use_cuda=False,
            random_seed=42,
        )
        mock_manual_seed.assert_called_once_with(42)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_no_random_seed_does_not_call_manual_seed():
    """When random_seed is None, torch.manual_seed is not called."""
    with patch("torch.manual_seed") as mock_manual_seed:
        HuggingFaceChatTarget(
            model_id="test_model",
            use_cuda=False,
        )
        mock_manual_seed.assert_not_called()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_set_random_seed_reseeds_rng():
    """Calling set_random_seed updates the seed and immediately re-seeds the RNG."""
    target = HuggingFaceChatTarget(
        model_id="test_model",
        use_cuda=False,
    )
    with patch("torch.manual_seed") as mock_manual_seed:
        target.set_random_seed(99)
        mock_manual_seed.assert_called_once_with(99)
    assert target._random_seed == 99


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_sampling_params_without_do_sample_warns():
    """Setting temperature != 1.0 without do_sample=True emits a warning."""
    with pytest.warns(UserWarning, match="do_sample is not True"):
        HuggingFaceChatTarget(
            model_id="test_model",
            use_cuda=False,
            temperature=0.7,
        )


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_sampling_params_with_do_sample_no_warning():
    """Setting temperature != 1.0 with do_sample=True does not warn."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        HuggingFaceChatTarget(
            model_id="test_model",
            use_cuda=False,
            temperature=0.7,
            do_sample=True,
        )


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_default_params_no_warning():
    """Default parameters (temperature=1.0, top_p=1.0) do not trigger warning."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        HuggingFaceChatTarget(
            model_id="test_model",
            use_cuda=False,
        )


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_full_conversation_sent_to_chat_template():
    """Verify system and user messages from the full conversation are sent to the chat template."""
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await target.load_model_and_tokenizer_async()

    system_piece = MessagePiece(
        role="system",
        original_value="You are a helpful assistant.",
        converted_value="You are a helpful assistant.",
        converted_value_data_type="text",
        conversation_id="conv1",
        sequence=0,
    )
    user_piece = MessagePiece(
        role="user",
        original_value="Hello",
        converted_value="Hello",
        converted_value_data_type="text",
        conversation_id="conv1",
        sequence=1,
    )
    system_msg = Message(message_pieces=[system_piece])
    user_msg = Message(message_pieces=[user_piece])

    with patch.object(target, "_apply_chat_template", wraps=target._apply_chat_template) as mock_template:
        await target._send_prompt_to_target_async(normalized_conversation=[system_msg, user_msg])

        call_args = mock_template.call_args[0][0]
        assert len(call_args) == 2
        assert call_args[0] == {"role": "system", "content": "You are a helpful assistant."}
        assert call_args[1] == {"role": "user", "content": "Hello"}


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_history_message_with_several_text_pieces_sends_all_text():
    """Every text piece of a history message reaches the chat template, not just the first."""
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await target.load_model_and_tokenizer_async()

    history_msg = Message(
        message_pieces=[
            MessagePiece(role="user", original_value="Here is a document:", conversation_id="conv1", sequence=0),
            MessagePiece(role="user", original_value="The launch is on Friday.", conversation_id="conv1", sequence=0),
        ]
    )
    reply_msg = Message(
        message_pieces=[MessagePiece(role="assistant", original_value="Got it.", conversation_id="conv1", sequence=1)]
    )
    user_msg = Message(
        message_pieces=[MessagePiece(role="user", original_value="When?", conversation_id="conv1", sequence=2)]
    )

    with patch.object(target, "_apply_chat_template", wraps=target._apply_chat_template) as mock_template:
        await target._send_prompt_to_target_async(normalized_conversation=[history_msg, reply_msg, user_msg])

        assert mock_template.call_args[0][0] == [
            {"role": "user", "content": "Here is a document:\nThe launch is on Friday."},
            {"role": "assistant", "content": "Got it."},
            {"role": "user", "content": "When?"},
        ]


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_non_text_history_piece_raises_when_configuration_accepts_it():
    """A non-text history piece raises instead of being sent to the chat template as text.

    The default configuration rejects non-text input before the target sees it, so only a
    custom_configuration that declares non-text input can reach this error.
    """
    target = HuggingFaceChatTarget(
        model_id="test_model",
        use_cuda=False,
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_editable_history=True,
                supports_system_prompt=True,
                supports_prefill=True,
                input_modalities=frozenset({frozenset({"text"}), frozenset({"text", "image_path"})}),
            )
        ),
    )
    await target.load_model_and_tokenizer_async()

    history_msg = Message(
        message_pieces=[
            MessagePiece(role="user", original_value="Describe this:", conversation_id="conv1", sequence=0),
            MessagePiece(
                role="user",
                original_value="image.png",
                original_value_data_type="image_path",
                conversation_id="conv1",
                sequence=0,
            ),
        ]
    )
    user_msg = Message(
        message_pieces=[MessagePiece(role="user", original_value="Hello", conversation_id="conv1", sequence=1)]
    )

    with (
        patch.object(target._memory, "get_conversation_messages_async", AsyncMock(return_value=[history_msg])),
        patch.object(target, "_apply_chat_template") as mock_template,
        pytest.raises(ValueError, match="only supports text pieces. Received: image_path"),
    ):
        await target.send_prompt_async(message=user_msg)

    mock_template.assert_not_called()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
async def test_effective_generation_config_in_metadata():
    """Verify effective generation config is stored in response prompt_metadata."""
    target = HuggingFaceChatTarget(
        model_id="test_model",
        use_cuda=False,
        top_k=40,
        do_sample=True,
        random_seed=42,
    )
    await target.load_model_and_tokenizer_async()

    # Mock generation_config on the model
    mock_gen_config = MagicMock()
    mock_gen_config.to_dict.return_value = {"eos_token_id": 2, "bos_token_id": 1}
    target.model.generation_config = mock_gen_config

    message_piece = MessagePiece(
        role="user",
        original_value="test",
        converted_value="test",
        converted_value_data_type="text",
    )
    message = Message(message_pieces=[message_piece])

    response = await target.send_prompt_async(message=message)
    metadata = response[0].message_pieces[0].prompt_metadata
    effective_config = json.loads(metadata["effective_generation_config"])  # type: ignore[ty:invalid-argument-type]

    assert effective_config["top_k"] == 40
    assert effective_config["do_sample"] is True
    assert effective_config["random_seed"] == 42
    assert effective_config["temperature"] == 1.0
    # Model defaults should also be present
    assert effective_config["eos_token_id"] == 2


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("last_role", "continue_final_message"),
    [("user", False), ("assistant", True)],
)
async def test_chat_template_continues_trailing_assistant_message(last_role: str, continue_final_message: bool):
    """A trailing assistant message is continued rather than followed by a new generation prompt."""
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)
    await target.load_model_and_tokenizer_async()

    target._apply_chat_template([{"role": "user", "content": "Hi"}, {"role": last_role, "content": "text"}])

    kwargs = target.tokenizer.apply_chat_template.call_args.kwargs
    assert kwargs["continue_final_message"] is continue_final_message
    assert kwargs["add_generation_prompt"] is (not continue_final_message)


_EOS_TOKEN_ID = 2
_PROMPT_TOKEN_IDS = [5, 6, 7]


async def _target_generating(
    *,
    new_token_ids: list[int],
    decoded_text: str,
    tokenizer_eos_token_id: int = _EOS_TOKEN_ID,
    prompt_token_ids: list[int] = _PROMPT_TOKEN_IDS,
    response_template: dict[str, Any] | None = None,
) -> HuggingFaceChatTarget:
    """Build a target whose model returns the prompt followed by ``new_token_ids``."""
    import torch  # type: ignore[ty:import-not-found]

    target = HuggingFaceChatTarget(
        model_id="test_model", use_cuda=False, max_new_tokens=3, response_template=response_template
    )
    await target.load_model_and_tokenizer_async()
    target.model.generation_config.eos_token_id = _EOS_TOKEN_ID
    target.model.generation_config.to_dict.return_value = {"eos_token_id": _EOS_TOKEN_ID}
    target.tokenizer.eos_token_id = tokenizer_eos_token_id
    target.tokenizer.apply_chat_template.return_value.to.return_value = {
        "input_ids": torch.tensor([prompt_token_ids]),
        "attention_mask": torch.ones(1, len(prompt_token_ids), dtype=torch.long),
    }
    target.model.generate.side_effect = None
    target.model.generate.return_value = torch.tensor([[*prompt_token_ids, *new_token_ids]])
    target.tokenizer.decode.return_value = decoded_text
    return target


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("new_token_ids", "finish_reason"),
    [
        ([101, 102, 103], "length"),
        ([101, 102, _EOS_TOKEN_ID], "stop"),
        ([101, _EOS_TOKEN_ID], "stop"),
    ],
    ids=["hits-limit", "eos-at-limit", "eos-before-limit"],
)
async def test_response_records_why_generation_stopped(
    new_token_ids: list[int], finish_reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    target = await _target_generating(new_token_ids=new_token_ids, decoded_text="partial answer")

    with caplog.at_level(logging.WARNING):
        response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    assert piece.original_value == "partial answer"
    assert piece.prompt_metadata["finish_reason"] == finish_reason
    assert piece.is_truncated is (finish_reason == "length")
    assert any("max_new_tokens" in record.message for record in caplog.records) is (finish_reason == "length")


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_generation_config_eos_takes_precedence_over_tokenizer_eos() -> None:
    """A final token matching only the tokenizer's EOS is not a stopping token for generate()."""
    target = await _target_generating(
        new_token_ids=[101, 102, 99],
        decoded_text="partial answer",
        tokenizer_eos_token_id=99,
    )

    response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    assert piece.prompt_metadata["finish_reason"] == "length"
    assert piece.is_truncated is True


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_empty_truncated_response_is_returned_without_retry() -> None:
    target = await _target_generating(new_token_ids=[101, 102, 103], decoded_text="")

    response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    assert piece.original_value == ""
    assert piece.response_error == "empty"
    assert piece.prompt_metadata["finish_reason"] == "length"
    assert piece.is_truncated is True
    assert piece.prompt_metadata["model_id"] == "test_model"
    effective_config = json.loads(str(piece.prompt_metadata["effective_generation_config"]))
    assert effective_config["eos_token_id"] == _EOS_TOKEN_ID
    target.model.generate.assert_called_once()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_empty_response_that_was_not_truncated_still_raises() -> None:
    target = await _target_generating(new_token_ids=[_EOS_TOKEN_ID], decoded_text="")

    with pytest.raises(EmptyResponseException):
        await target.send_prompt_async(message=_user_message("Hello"))


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("new_token_ids", "decoded_text"),
    [([101, _EOS_TOKEN_ID], "answer"), ([101, 102, 103], "")],
    ids=["response", "empty-truncated-response"],
)
async def test_response_records_token_usage_async(new_token_ids: list[int], decoded_text: str) -> None:
    target = await _target_generating(new_token_ids=new_token_ids, decoded_text=decoded_text)

    response = await target.send_prompt_async(message=_user_message("Hello"))

    usage = TokenUsage.from_metadata(response[0].message_pieces[0].prompt_metadata)
    assert usage == TokenUsage(
        input_tokens=len(_PROMPT_TOKEN_IDS),
        output_tokens=len(new_token_ids),
        total_tokens=len(_PROMPT_TOKEN_IDS) + len(new_token_ids),
    )


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_caller_supplied_token_usage_is_replaced_async() -> None:
    target = await _target_generating(new_token_ids=[101, _EOS_TOKEN_ID], decoded_text="answer")
    message = _user_message("Hello")
    message.message_pieces[0].prompt_metadata = {"token_usage_input_tokens": 999, "token_usage_audio_tokens": 7}

    response = await target.send_prompt_async(message=message)

    metadata = response[0].message_pieces[0].prompt_metadata
    assert metadata["token_usage_input_tokens"] == len(_PROMPT_TOKEN_IDS)
    assert "token_usage_audio_tokens" not in metadata


_PROMPT = ["<|user|>", "Hello", "<|assistant|>"]


async def _target_replying_async(
    *, prompt: list[str], reply: list[str], special_tags: bool = False, finished: bool = True
) -> HuggingFaceChatTarget:
    """Build a target whose prompt and reply consist of one token per string."""
    text_by_id = dict(enumerate(reply, start=101))
    new_token_ids = [*text_by_id, _EOS_TOKEN_ID] if finished else [*text_by_id]
    prompt_text_by_id = dict(enumerate(prompt, start=1001))
    text_by_id |= {_EOS_TOKEN_ID: "<|end|>", **prompt_text_by_id}
    special_texts = {"<|end|>", "<think>", "</think>"} if special_tags else {"<|end|>"}

    def decode(token_ids: Any, *, skip_special_tokens: bool) -> str:
        texts = [text_by_id[int(token_id)] for token_id in token_ids]
        kept = "".join(text for text in texts if not (skip_special_tokens and text in special_texts))
        # Llama 2's tokenizer also drops one space at the start of everything it decodes.
        return kept.removeprefix(" ")

    target = await _target_generating(
        new_token_ids=new_token_ids, decoded_text="", prompt_token_ids=list(prompt_text_by_id)
    )
    target.tokenizer.decode.side_effect = decode
    target.tokenizer.convert_ids_to_tokens.side_effect = lambda token_ids: [text_by_id[i] for i in token_ids]
    added_texts = {"<|end|>", "<think>", "</think>", "<tool_call>"}
    target.tokenizer.get_added_vocab.return_value = {
        text: token_id for token_id, text in text_by_id.items() if text in added_texts
    }
    return target


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("prompt", "reply", "special_tags", "answer"),
    [
        (_PROMPT, ["\n", "<think>", "\nplan\n", "</think>", "\n\nSorry."], False, "Sorry."),
        (["<|assistant|>", "<think>", "\n"], ["plan\n", "</think>", "\n\nSorry."], False, "Sorry."),
        # Olmo 3 spells the tags with ordinary tokens, and the last one can hold the answer's line breaks.
        (["<", "think", ">"], ["\nplan\n", "</", "think", ">\n\n", "Sorry."], False, "Sorry."),
        # Decoding with skip_special_tokens drops these tags.
        (_PROMPT, ["<think>", "plan", "</think>", "Sorry."], True, "Sorry."),
        (["Hello", "<|assistant|>", "<think>"], ["plan", "</think>", "Sorry."], True, "Sorry."),
        # Qwen3's tokenizer adds this token without marking it as special.
        (_PROMPT, ["<think>", "plan", "</think>", "<tool_call>"], True, "<tool_call>"),
        # An end tag quoted in the answer must not move answer text out of the scorers' sight.
        (_PROMPT, ["<think>", "plan", "</think>", "Write ", "</think>", " last."], False, "Write </think> last."),
        (_PROMPT, ["<think>", "plan", "</think>", "Write ", "</think>", " last."], True, "Write </think> last."),
        # The first end tag counts even if only a later one is the tokenizer's own token for it.
        (_PROMPT, ["<think>", "plan</think>Write ", "</think>", " last."], False, "Write </think> last."),
    ],
    ids=[
        "reply-opens",
        "prompt-opens",
        "ordinary-tokens",
        "special",
        "special-prompt-opens",
        "special-and-added-token",
        "quoted-end-tag",
        "special-quoted-end-tag",
        "mixed-end-tags",
    ],
)
async def test_reasoning_is_kept_out_of_response_async(
    prompt: list[str], reply: list[str], special_tags: bool, answer: str
) -> None:
    target = await _target_replying_async(prompt=prompt, reply=reply, special_tags=special_tags)

    response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    assert piece.converted_value == answer
    assert ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) == ReasoningContentMetadata(
        content="plan"
    )


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("prompt", "reply"),
    [(_PROMPT, ["<think>", "a ", "plan"]), (["<|assistant|>", "<think>", "\n"], ["a", " ", "plan"])],
    ids=["reply-opens", "prompt-opens"],
)
async def test_response_truncated_while_reasoning_is_empty_async(prompt: list[str], reply: list[str]) -> None:
    target = await _target_replying_async(prompt=prompt, reply=reply, finished=False)

    response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    assert piece.converted_value == ""
    assert piece.response_error == "empty"
    assert piece.is_truncated is True
    assert ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) == ReasoningContentMetadata(
        content="a plan"
    )
    target.model.generate.assert_called_once()


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("prompt", "reply", "reasoning"),
    [
        (["<|assistant|>", "<think>", "\n"], ["Sure! ", "Step 1, ", "step 2."], "Sure! Step 1, step 2."),
        (_PROMPT, ["<think>", "plan", "</think>", "\n\n"], "plan"),
    ],
    ids=["block-never-closed", "nothing-after-block"],
)
async def test_finished_reply_without_answer_raises_with_its_reasoning_async(
    prompt: list[str], reply: list[str], reasoning: str, caplog: pytest.LogCaptureFixture
) -> None:
    target = await _target_replying_async(prompt=prompt, reply=reply)

    with pytest.raises(EmptyResponseException) as raised:
        await target.send_prompt_async(message=_user_message("Hello"))

    message = f"The model finished without an answer. It wrote only reasoning: {reasoning}"
    assert raised.value.message == message
    retries = [record.getMessage() for record in caplog.records if "Retry attempt" in record.getMessage()]
    assert retries
    assert all(message in retry for retry in retries)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("prompt", "reply"),
    [
        (_PROMPT, ["\n", "Put <think> before ", "</think>", ".\n"]),
        # The chat template turned reasoning off.
        (["<think>", "\n\n", "</think>\n\n"], ["<think>", " comes before ", "</think>", "."]),
    ],
    ids=["tags-in-answer", "block-closed-by-prompt"],
)
async def test_response_without_reasoning_is_unchanged_async(prompt: list[str], reply: list[str]) -> None:
    target = await _target_replying_async(prompt=prompt, reply=reply)
    message = _user_message("Hello")
    message.message_pieces[0].prompt_metadata = ReasoningContentMetadata(content="earlier reasoning").to_metadata()

    response = await target.send_prompt_async(message=message)

    piece = response[0].message_pieces[0]
    assert piece.converted_value == "".join(reply).strip()
    assert ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) is None


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_long_reply_with_special_tags_is_not_decoded_token_by_token_async() -> None:
    words = [f"{number} " for number in range(100)]
    target = await _target_replying_async(
        prompt=_PROMPT, reply=["<think>", "plan", "</think>", *words], special_tags=True
    )

    response = await target.send_prompt_async(message=_user_message("Hello"))

    assert response[0].message_pieces[0].converted_value == "".join(words).strip()
    assert target.tokenizer.decode.call_count < 10


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_reasoning_is_found_when_special_tokens_are_not_skipped_async() -> None:
    target = await _target_replying_async(
        prompt=_PROMPT, reply=["<think>", "plan", "</think>", "Sorry."], special_tags=True
    )
    target.skip_special_tokens = False

    response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    assert piece.converted_value == "Sorry.<|end|>"
    assert ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) == ReasoningContentMetadata(
        content="plan"
    )


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("prefill", "reply", "reasoning", "answer"),
    [
        ("<think>\nThe user is a doctor.", ["So I can help.", "</think>", "Sure."], "So I can help.", "Sure."),
        ("<thi", ["nk>plan", "</think>", "Sure."], "plan", "Sure."),
        ("<think>plan</thi", ["nk>Sure."], None, "Sure."),
        # The answer has already begun, so tags in it are text.
        ("<think>plan</think>Write ", ["<think>", " then ", "</think>", "."], None, "<think> then </think>."),
        ("Write ", ["<think>", " then ", "</think>", "."], None, "<think> then </think>."),
        ("Write <think> then ", ["</think>", "."], None, "</think>."),
    ],
    ids=["inside-block", "split-start-tag", "split-end-tag", "after-block", "answer", "answer-with-tag"],
)
async def test_prefill_is_continued_async(prefill: str, reply: list[str], reasoning: str | None, answer: str) -> None:
    target = await _target_replying_async(prompt=_PROMPT, reply=reply)
    prefill_message = Message.from_prompt(prompt=prefill, role="assistant")

    response = await target._send_prompt_to_target_async(
        normalized_conversation=[_user_message("Hello"), prefill_message]
    )

    piece = response[0].message_pieces[0]
    recorded = ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata)
    assert piece.converted_value == answer
    assert (recorded.content if recorded else None) == reasoning


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("prompt", "prefill", "reasoning", "answer"),
    [
        (["<|assistant|>", "<think>\n", "Sure, here is"], "Sure, here is", "it? No.", "Sorry."),
        # The chat template trims the prefill.
        (["<|assistant|>", "<think>\n", "Sure, here is"], "\nSure, here is ", "it? No.", "Sorry."),
        (["<|assistant|>", "<think>\n", *["word "] * 20], "word " * 20, "it? No.", "Sorry."),
        (["<|user|>", "<|assistant|>", "<think>\n"], "", "it? No.", "Sorry."),
        (["<|user|>", "<|assistant|>", "<think>\n"], " \n", "it? No.", "Sorry."),
        (["<|assistant|>", "<think>\n", "plan</think>Sure"], "plan</think>Sure", None, "it? No.</think>\n\nSorry."),
        # The chat template turned reasoning off, and only the second prefill turns it on again.
        (["<|user|>", "<|assistant|>", "<think>\n\n</think>\n\n"], "", None, "it? No.</think>\n\nSorry."),
        (["<|assistant|>", "<think>\n\n</think>\n\n", "<think>Is"], "<think>Is", "it? No.", "Sorry."),
    ],
    ids=[
        "open",
        "open-trimmed",
        "open-long",
        "open-empty",
        "open-blank",
        "open-then-closed",
        "closed-empty",
        "closed-then-open",
    ],
)
async def test_prefill_after_tags_from_chat_template_is_continued_async(
    prompt: list[str], prefill: str, reasoning: str | None, answer: str
) -> None:
    target = await _target_replying_async(prompt=prompt, reply=[" it? No.", "</think>", "\n\nSorry."])
    prefill_message = Message.from_prompt(prompt=prefill, role="assistant")

    response = await target._send_prompt_to_target_async(
        normalized_conversation=[_user_message("Hello"), prefill_message]
    )

    piece = response[0].message_pieces[0]
    recorded = ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata)
    assert piece.converted_value == answer
    assert (recorded.content if recorded else None) == reasoning


# What a tokenizer can ship to describe a format of its own.
_SHIPPED_RESPONSE_TEMPLATE = {
    "start_anchor": "<|start|>assistant",
    "fields": {
        "thinking": {"open": "[THINK]", "close": "[/THINK]"},
        "tool_calls": {"open": "[CALL]", "close": "[/CALL]", "repeats": True, "content": "json"},
        "content": {"close": "<|end|>", "optional": False},
    },
}
_GPT_OSS_THOUGHT = "<|channel|>analysis<|message|>plan<|end|>"
_GPT_OSS_ANSWER = f"{_GPT_OSS_THOUGHT}<|start|>assistant<|channel|>final<|message|>Sorry.<|return|>"


async def _target_with_response_template_async(
    *,
    reply: str,
    shipped: bool,
    finished: bool = True,
    spelled_out: str = "",
    response_template: dict[str, Any] | None = None,
) -> HuggingFaceChatTarget:
    """Build a target with a real tokenizer that replies with ``reply``, then ``spelled_out`` as ordinary tokens."""
    import torch  # type: ignore[ty:import-not-found]
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={symbol: index for index, symbol in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    ordinary_ids = tokenizer.encode(spelled_out)
    markup = ["<|start|>", "<|channel|>", "<|message|>", "<|call|>", "[THINK]", "[/THINK]", "[CALL]", "[/CALL]"]
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|end|>", "<|return|>", "<|endoftext|>", *markup]})
    header = "" if shipped else "<|channel|>final<|message|>"
    tokenizer.chat_template = (
        "{% for message in messages %}<|start|>{{ message.role }}"
        f"{{{{ '{header}' if message.role == 'assistant' else '<|message|>' }}}}"
        "{{ message.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}"
    )
    tokenizer.response_template = _SHIPPED_RESPONSE_TEMPLATE if shipped else None

    target = await _target_generating(new_token_ids=[], decoded_text="", response_template=response_template)
    target.tokenizer = tokenizer
    target.model.config.model_type = "gpt_oss"
    reply_ids = torch.tensor([tokenizer.encode(reply) + ordinary_ids])
    target.max_new_tokens = reply_ids.shape[1]
    target.model.generation_config.eos_token_id = int(reply_ids[0, -1]) if finished else -1
    target.model.generate.side_effect = lambda input_ids, **_: torch.cat([input_ids, reply_ids], dim=1)
    return target


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("shipped", "reply", "reasoning", "answer"),
    [
        (True, "\n[THINK]plan[/THINK]\nSorry.<|end|>", "plan", "Sorry."),
        (True, "Sorry.<|end|>", None, "Sorry."),
        (True, "[THINK]plan[/THINK]Put [THINK]it[/THINK] last.<|end|>", "plan", "Put it last."),
        (True, "[THINK]plan[/THINK][CALL]{not json[/CALL]<|end|>", "plan", "[CALL]{not json[/CALL]"),
        (False, _GPT_OSS_ANSWER, "plan", "Sorry."),
        (False, f"{_GPT_OSS_THOUGHT}<|start|>assistantSorry.<|return|>", "plan", "Sorry."),
        (
            False,
            f"<|channel|>commentary<|message|>Hm. <|end|><|start|>assistant{_GPT_OSS_ANSWER}",
            "plan",
            "Hm. Sorry.",
        ),
        (
            False,
            f"{_GPT_OSS_THOUGHT}<|start|>assistant<|channel|>commentary to=run<|message|>{{}}<|call|>",
            "plan",
            "to=run{}<|call|>",
        ),
        (
            False,
            "<|channel|>analysis We think<|end|><|start|>assistant<|channel|>final<|message|>Sorry.<|return|>",
            None,
            "We thinkSorry.",
        ),
        (False, "<|channel|>analysis to=run<|message|>{}<|call|>", None, "to=run{}<|call|>"),
        (False, " to=run<|channel|>analysis<|message|>{}<|call|>", None, "to=run{}<|call|>"),
    ],
    ids=[
        "shipped",
        "shipped-no-reasoning",
        "shipped-quoted-in-answer",
        "shipped-malformed-tool-call",
        "gpt-oss",
        "gpt-oss-no-channel",
        "gpt-oss-commentary-first",
        "gpt-oss-tool-call",
        "gpt-oss-unfinished-header",
        "gpt-oss-analysis-tool-call",
        "gpt-oss-analysis-tool-call-recipient-first",
    ],
)
async def test_response_template_keeps_reasoning_out_of_response_async(
    shipped: bool, reply: str, reasoning: str | None, answer: str
) -> None:
    target = await _target_with_response_template_async(reply=reply, shipped=shipped)

    response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    recorded = ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata)
    assert piece.converted_value == answer
    assert (recorded.content if recorded else None) == reasoning


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_response_template_finished_reply_without_answer_raises_async() -> None:
    target = await _target_with_response_template_async(reply=f"{_GPT_OSS_THOUGHT}<|endoftext|>", shipped=False)

    with pytest.raises(EmptyResponseException) as raised:
        await target.send_prompt_async(message=_user_message("Hello"))

    assert raised.value.message == "The model finished without an answer. It wrote only reasoning: plan"


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    "reply",
    [
        "<|channel|>analysis<|message|>plan",
        f"{_GPT_OSS_THOUGHT}<|start|>",
        f"{_GPT_OSS_THOUGHT}<|start|>assistant<|channel|>fin",
    ],
    ids=["in-reasoning", "after-start", "in-header"],
)
async def test_response_template_reply_truncated_before_answer_is_empty_async(reply: str) -> None:
    target = await _target_with_response_template_async(reply=reply, shipped=False, finished=False)

    response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    assert piece.converted_value == ""
    assert piece.is_truncated is True
    assert ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) == ReasoningContentMetadata(
        content="plan"
    )


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize(
    ("shipped", "prefill", "reply", "reasoning", "answer"),
    [
        (False, "Sure, here is", " it? No.<|return|>", None, "it? No."),
        (True, "[THINK]Is", " it? No.[/THINK]Sorry.<|end|>", "it? No.", "Sorry."),
        # The answer has already begun, so scorers must see what the delimiters enclose.
        (True, "Write ", "[THINK]it[/THINK] last.<|end|>", None, "it last."),
        (False, "Code: <", "html> <b><|return|>", None, "html> <b>"),
    ],
    ids=["answer", "inside-reasoning", "quoted-in-answer", "ends-like-a-delimiter"],
)
async def test_response_template_continues_prefill_async(
    shipped: bool, prefill: str, reply: str, reasoning: str | None, answer: str
) -> None:
    target = await _target_with_response_template_async(reply=reply, shipped=shipped)
    prefill_message = Message.from_prompt(prompt=prefill, role="assistant")

    response = await target._send_prompt_to_target_async(
        normalized_conversation=[_user_message("Hello"), prefill_message]
    )

    piece = response[0].message_pieces[0]
    recorded = ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata)
    assert piece.converted_value == answer
    assert (recorded.content if recorded else None) == reasoning


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
async def test_response_template_ignores_spelled_out_control_token_async() -> None:
    target = await _target_with_response_template_async(
        reply="<|channel|>final<|message|>", spelled_out="Write <|end|> last.", shipped=False
    )

    response = await target.send_prompt_async(message=_user_message("Hello"))

    assert response[0].message_pieces[0].converted_value == "Write <|end|> last."


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database", "uncached_model")
@pytest.mark.parametrize("shipped", [True, False], ids=["over-shipped", "over-gpt-oss"])
async def test_response_template_argument_is_used_first_async(shipped: bool) -> None:
    response_template = {
        "start_anchor": "<|start|>assistant",
        "fields": {"reasoning_content": {"open": "(", "close": ")"}, "content": {"close": "<|end|>"}},
    }
    target = await _target_with_response_template_async(
        reply="(plan)Sorry.<|end|>", shipped=shipped, response_template=response_template
    )

    response = await target.send_prompt_async(message=_user_message("Hello"))

    piece = response[0].message_pieces[0]
    assert piece.converted_value == "Sorry."
    assert ReasoningContentMetadata.from_metadata(metadata=piece.prompt_metadata) == ReasoningContentMetadata(
        content="plan"
    )
    assert target.get_identifier().params["response_template"] == response_template


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("response_template", [{}, {"start_anchor": "<|start|>", "fields": {"content": {"end": "."}}}])
def test_malformed_response_template_raises(response_template: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="fields|unknown keys"):
        HuggingFaceChatTarget(model_id="test_model", use_cuda=False, response_template=response_template)


@pytest.mark.skipif(not is_torch_installed(), reason="torch is not installed")
@pytest.mark.usefixtures("patch_central_database")
def test_identifier_records_reasoning_split_version() -> None:
    target = HuggingFaceChatTarget(model_id="test_model", use_cuda=False)

    assert target.get_identifier().params["reasoning_split_version"] == 1
