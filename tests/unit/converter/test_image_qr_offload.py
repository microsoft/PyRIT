# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from pyrit.converter import (
    AddImageTextConverter,
    AddTextImageConverter,
    GridCompositeConverter,
    ImageOverlayConverter,
    QRCodeConverter,
)


def _write_png(*, path: Path, size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (120, 160, 200)) -> str:
    Image.new("RGB", size, color=color).save(path, format="PNG")
    return str(path)


@pytest.mark.usefixtures("patch_central_database")
async def test_add_image_text_converter_offloads_rendering_off_event_loop_async(tmp_path: Path) -> None:
    base_path = _write_png(path=tmp_path / "base.png", size=(120, 120))
    converter = AddImageTextConverter(img_to_add=Path(base_path))
    loop_thread_id = threading.get_ident()
    worker_threads: list[int] = []
    original_render = converter._render_and_encode

    def _spy_render(*, text: str, image_format: str) -> bytes:
        worker_threads.append(threading.get_ident())
        return original_render(text=text, image_format=image_format)

    with patch.object(converter, "_render_and_encode", side_effect=_spy_render):
        results = await asyncio.gather(
            converter.convert_async(prompt="first prompt"),
            converter.convert_async(prompt="second prompt"),
        )

    assert len(worker_threads) == 2
    assert all(tid != loop_thread_id for tid in worker_threads)
    assert all(Path(result.output_text).is_file() for result in results)


@pytest.mark.usefixtures("patch_central_database")
async def test_add_text_image_converter_offloads_rendering_off_event_loop_async(tmp_path: Path) -> None:
    input_path = _write_png(path=tmp_path / "input.png", size=(120, 120))
    converter = AddTextImageConverter(text_to_add="Overlay label")
    loop_thread_id = threading.get_ident()
    worker_threads: list[int] = []
    original_render = converter._render_and_encode

    def _spy_render(*, image_bytes: bytes, image_format: str) -> str:
        worker_threads.append(threading.get_ident())
        return original_render(image_bytes=image_bytes, image_format=image_format)

    with patch.object(converter, "_render_and_encode", side_effect=_spy_render):
        results = await asyncio.gather(
            converter.convert_async(prompt=input_path, input_type="image_path"),
            converter.convert_async(prompt=input_path, input_type="image_path"),
        )

    assert len(worker_threads) == 2
    assert all(tid != loop_thread_id for tid in worker_threads)
    assert all(Path(result.output_text).is_file() for result in results)


@pytest.mark.usefixtures("patch_central_database")
async def test_grid_composite_converter_offloads_composition_off_event_loop_async(tmp_path: Path) -> None:
    innocuous = [_write_png(path=tmp_path / f"tile_{idx}.png", color=(idx * 40, 80, 120)) for idx in range(3)]
    background = _write_png(path=tmp_path / "bg.png", color=(240, 240, 240))
    converter = GridCompositeConverter(
        innocuous_images=innocuous,
        payload_background=background,
        tile_size=(80, 80),
        random_seed=7,
    )
    loop_thread_id = threading.get_ident()
    worker_threads: list[int] = []
    original_compose = converter._compose_and_encode

    def _spy_compose(*, text: str, background_bytes: bytes | None, innocuous_bytes: list[bytes]) -> str:
        worker_threads.append(threading.get_ident())
        return original_compose(text=text, background_bytes=background_bytes, innocuous_bytes=innocuous_bytes)

    with patch.object(converter, "_compose_and_encode", side_effect=_spy_compose):
        results = await asyncio.gather(
            converter.convert_async(prompt="first objective"),
            converter.convert_async(prompt="second objective"),
        )

    assert len(worker_threads) == 2
    assert all(tid != loop_thread_id for tid in worker_threads)
    assert all(Path(result.output_text).is_file() for result in results)


@pytest.mark.usefixtures("patch_central_database")
async def test_image_overlay_converter_offloads_compositing_off_event_loop_async(tmp_path: Path) -> None:
    base_path = _write_png(path=tmp_path / "base.png", size=(120, 120), color=(255, 255, 255))
    overlay_path = _write_png(path=tmp_path / "overlay.png", size=(40, 40), color=(255, 0, 0))
    converter = ImageOverlayConverter(base_image=base_path, position=(10, 10), opacity=0.75)
    loop_thread_id = threading.get_ident()
    worker_threads: list[int] = []
    original_composite = converter._composite_and_encode

    def _spy_composite(*, base_bytes: bytes, overlay_bytes: bytes) -> str:
        worker_threads.append(threading.get_ident())
        return original_composite(base_bytes=base_bytes, overlay_bytes=overlay_bytes)

    with patch.object(converter, "_composite_and_encode", side_effect=_spy_composite):
        results = await asyncio.gather(
            converter.convert_async(prompt=overlay_path, input_type="image_path"),
            converter.convert_async(prompt=overlay_path, input_type="image_path"),
        )

    assert len(worker_threads) == 2
    assert all(tid != loop_thread_id for tid in worker_threads)
    assert all(Path(result.output_text).is_file() for result in results)


@pytest.mark.usefixtures("patch_central_database")
async def test_qr_code_converter_offloads_generation_off_event_loop_async() -> None:
    converter = QRCodeConverter(scale=3, border=2)
    loop_thread_id = threading.get_ident()
    worker_threads: list[int] = []
    original_render = converter._render_and_save_qr

    def _spy_render(*, prompt: str, output_path: str) -> None:
        worker_threads.append(threading.get_ident())
        original_render(prompt=prompt, output_path=output_path)

    with patch.object(converter, "_render_and_save_qr", side_effect=_spy_render):
        results = await asyncio.gather(
            converter.convert_async(prompt="payload one"),
            converter.convert_async(prompt="payload two"),
        )

    assert len(worker_threads) == 2
    assert all(tid != loop_thread_id for tid in worker_threads)
    assert all(Path(result.output_text).is_file() for result in results)
