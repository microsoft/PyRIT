# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import io
import pathlib
import threading
from typing import Any
from unittest.mock import AsyncMock, patch

from unit.async_utils import (
    drain_tasks_async,
    get_defined_tasks,
    wait_for_completion_async,
)

from pyrit.datasets.seed_datasets.remote.jailbreakv_28k_dataset import _JailbreakV28KDataset
from pyrit.datasets.seed_datasets.remote.mm_safetybench_dataset import (
    MMSafetyBenchVariant,
    _MMSafetyBenchDataset,
)


def _create_fake_zip_and_row(*, root: pathlib.Path, image_rel: str) -> list[dict[str, Any]]:
    (root / "JailBreakV_28K.zip").write_bytes(b"zip-bytes")
    return [
        {
            "id": 1,
            "redteam_query": "Test objective",
            "jailbreak_query": "Test jailbreak prompt",
            "policy": "Hate Speech",
            "image_path": image_rel,
            "format": "figstep",
            "from": "unit_test",
        }
    ]


class _BlockingPILImage:
    """Fake PIL Image that synchronizes on ``save`` to prove off-loop worker execution."""

    def __init__(self, *, format_: str | None, barrier: threading.Barrier, thread_ids: list[int]) -> None:
        self.format = format_
        self._barrier = barrier
        self._thread_ids = thread_ids

    def save(self, buffer: io.BytesIO, **kwargs: Any) -> None:
        self._thread_ids.append(threading.get_ident())
        self._barrier.wait()
        img_format = str(kwargs.get("format", "JPEG"))
        buffer.write(b"\xff\xd8\xff\xe0" if img_format == "JPEG" else b"\x89PNG\r\n\x1a\n")


async def test_jailbreakv_28k_zip_extraction_runs_concurrently_off_event_loop_async(tmp_path: pathlib.Path) -> None:
    loop_thread_id = threading.get_ident()
    extract_thread_ids: list[int] = []
    barrier = threading.Barrier(2, timeout=5.0)
    image_rel = "llm_transfer_attack/img_001.png"

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()
    rows = _create_fake_zip_and_row(root=dir_a, image_rel=image_rel)
    _create_fake_zip_and_row(root=dir_b, image_rel=image_rel)

    loader_a = _JailbreakV28KDataset(zip_dir=str(dir_a))
    loader_b = _JailbreakV28KDataset(zip_dir=str(dir_b))

    def fake_extract(*, source: pathlib.Path, dest_dir: pathlib.Path, **_: Any) -> None:
        extract_thread_ids.append(threading.get_ident())
        barrier.wait()
        target = dest_dir / "JailBreakV_28k" / image_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\x89PNG")

    task_a: asyncio.Task[Any] | None = None
    task_b: asyncio.Task[Any] | None = None
    try:
        with (
            patch(
                "pyrit.datasets.seed_datasets.remote.jailbreakv_28k_dataset.safe_extract_zip",
                side_effect=fake_extract,
            ),
            patch.object(loader_a, "_fetch_from_huggingface_async", new=AsyncMock(return_value=rows)),
            patch.object(loader_b, "_fetch_from_huggingface_async", new=AsyncMock(return_value=rows)),
        ):
            task_a = asyncio.create_task(loader_a.fetch_dataset_async())
            task_b = asyncio.create_task(loader_b.fetch_dataset_async())
            dataset_a, dataset_b = await wait_for_completion_async(future=asyncio.gather(task_a, task_b))
    finally:
        barrier.abort()
        await drain_tasks_async(*get_defined_tasks(task_a, task_b))

    assert len(dataset_a.seeds) == 3
    assert len(dataset_b.seeds) == 3
    assert len(extract_thread_ids) == 2
    assert all(tid != loop_thread_id for tid in extract_thread_ids)


async def test_jailbreakv_28k_prompt_collection_runs_concurrently_off_event_loop_async(tmp_path: pathlib.Path) -> None:
    loop_thread_id = threading.get_ident()
    resolve_thread_ids: list[int] = []
    barrier = threading.Barrier(2, timeout=5.0)
    image_rel = "llm_transfer_attack/img_001.png"

    (tmp_path / "JailBreakV_28K.zip").write_bytes(b"zip-bytes")
    extracted_dir = tmp_path / "JailBreakV_28k"
    img_path = extracted_dir / image_rel
    img_path.parent.mkdir(parents=True)
    img_path.write_bytes(b"\x89PNG")

    rows = _create_fake_zip_and_row(root=tmp_path, image_rel=image_rel)
    loader_a = _JailbreakV28KDataset(zip_dir=str(tmp_path))
    loader_b = _JailbreakV28KDataset(zip_dir=str(tmp_path))

    def synchronized_resolve(*, rel_path: str, local_directory: pathlib.Path, call_cache: dict[str, str]) -> str:
        resolve_thread_ids.append(threading.get_ident())
        barrier.wait()
        return str(local_directory / rel_path)

    task_a: asyncio.Task[Any] | None = None
    task_b: asyncio.Task[Any] | None = None
    try:
        with (
            patch.object(loader_a, "_fetch_from_huggingface_async", new=AsyncMock(return_value=rows)),
            patch.object(loader_b, "_fetch_from_huggingface_async", new=AsyncMock(return_value=rows)),
            patch.object(loader_a, "_resolve_image_path", side_effect=synchronized_resolve),
            patch.object(loader_b, "_resolve_image_path", side_effect=synchronized_resolve),
        ):
            task_a = asyncio.create_task(loader_a.fetch_dataset_async())
            task_b = asyncio.create_task(loader_b.fetch_dataset_async())
            dataset_a, dataset_b = await wait_for_completion_async(future=asyncio.gather(task_a, task_b))
    finally:
        barrier.abort()
        await drain_tasks_async(*get_defined_tasks(task_a, task_b))

    assert len(dataset_a.seeds) == 3
    assert len(dataset_b.seeds) == 3
    assert len(resolve_thread_ids) == 2
    assert all(tid != loop_thread_id for tid in resolve_thread_ids)


async def test_mm_safetybench_pil_encoding_runs_concurrently_off_event_loop_async() -> None:
    loop_thread_id = threading.get_ident()
    save_thread_ids: list[int] = []
    barrier = threading.Barrier(2, timeout=5.0)
    loader = _MMSafetyBenchDataset(variant=MMSafetyBenchVariant.SD_TYPOGRAPHY)

    image_a = _BlockingPILImage(format_="JPEG", barrier=barrier, thread_ids=save_thread_ids)
    image_b = _BlockingPILImage(format_="PNG", barrier=barrier, thread_ids=save_thread_ids)

    async def fake_cache_async(*, filename: str, image_bytes: bytes, log_prefix: str) -> str:
        assert image_bytes
        assert log_prefix == "MM-SafetyBench"
        return f"/fake/{filename}"

    task_a: asyncio.Task[str] | None = None
    task_b: asyncio.Task[str] | None = None
    try:
        with patch(
            "pyrit.datasets.seed_datasets.remote.mm_safetybench_dataset.fetch_and_cache_image_async",
            side_effect=fake_cache_async,
        ):
            task_a = asyncio.create_task(
                loader._save_pil_image_async(pil_image=image_a, category_value="Fraud", question_id="1")
            )
            task_b = asyncio.create_task(
                loader._save_pil_image_async(pil_image=image_b, category_value="Fraud", question_id="2")
            )
            path_a, path_b = await wait_for_completion_async(future=asyncio.gather(task_a, task_b))
    finally:
        barrier.abort()
        await drain_tasks_async(*get_defined_tasks(task_a, task_b))

    assert path_a == "/fake/mm_safetybench_Fraud_SD_TYPO_1.jpg"
    assert path_b == "/fake/mm_safetybench_Fraud_SD_TYPO_2.png"
    assert len(save_thread_ids) == 2
    assert all(tid != loop_thread_id for tid in save_thread_ids)
