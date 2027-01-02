# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from PIL import Image
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.converter import AzureSpeechTextToAudioConverter, ConverterResult, TransparencyAttackConverter


def _write_jpeg(*, path: Path, size: tuple[int, int] = (32, 32), color: tuple[int, int, int] = (128, 128, 128)) -> str:
    with Image.new("RGB", size, color=color) as img:
        img.save(path, format="JPEG")
    return str(path)


@pytest.mark.usefixtures("patch_central_database")
async def test_transparency_attack_converter_offloads_optimization_off_event_loop_async(tmp_path: Path) -> None:
    benign_path = _write_jpeg(path=tmp_path / "benign.jpg", color=(200, 200, 200))
    attack_path = _write_jpeg(path=tmp_path / "attack.jpg", color=(60, 60, 60))
    converter = TransparencyAttackConverter(benign_image_path=Path(benign_path), size=(24, 24), steps=4)
    loop_thread_id = threading.get_ident()
    worker_threads: list[int] = []
    barrier = threading.Barrier(2, timeout=TEST_WATCHDOG_SECONDS)
    original_optimize = converter._optimize_and_encode

    def _spy_optimize(*, prompt: str) -> str:
        worker_threads.append(threading.get_ident())
        barrier.wait()
        return original_optimize(prompt=prompt)

    with patch.object(converter, "_optimize_and_encode", side_effect=_spy_optimize):
        results = await asyncio.gather(
            converter.convert_async(prompt=attack_path, input_type="image_path"),
            converter.convert_async(prompt=attack_path, input_type="image_path"),
        )

    assert len(worker_threads) == 2
    assert len(set(worker_threads)) == 2
    assert all(tid != loop_thread_id for tid in worker_threads)
    assert all(isinstance(result, ConverterResult) and Path(result.output_text).is_file() for result in results)
    for result in results:
        with Image.open(result.output_text) as output_img:
            assert output_img.format == "PNG"
            assert output_img.mode == "LA"


@pytest.mark.usefixtures("patch_central_database")
async def test_transparency_attack_save_blended_image_offloads_encoding_off_event_loop_async(tmp_path: Path) -> None:
    benign_path = _write_jpeg(path=tmp_path / "benign.jpg")
    converter = TransparencyAttackConverter(benign_image_path=Path(benign_path), size=(16, 16), steps=2)
    loop_thread_id = threading.get_ident()
    worker_threads: list[int] = []
    original_encode = converter._encode_blended_image

    def _spy_encode(*, attack_image: np.ndarray, alpha: np.ndarray) -> str:
        worker_threads.append(threading.get_ident())
        return original_encode(attack_image=attack_image, alpha=alpha)

    attack_image = np.ones((16, 16), dtype=np.float32) * 0.4
    alpha = np.ones((16, 16), dtype=np.float32) * 0.6

    with patch.object(converter, "_encode_blended_image", side_effect=_spy_encode):
        saved_path = await converter._save_blended_image_async(attack_image, alpha=alpha)

    assert len(worker_threads) == 1
    assert worker_threads[0] != loop_thread_id
    assert Path(saved_path).is_file()


@pytest.mark.usefixtures("patch_central_database")
async def test_transparency_attack_converter_missing_input_raises_async(tmp_path: Path) -> None:
    benign_path = _write_jpeg(path=tmp_path / "benign.jpg")
    converter = TransparencyAttackConverter(benign_image_path=Path(benign_path), size=(16, 16), steps=2)

    with pytest.raises(ValueError, match="Input type 'text' not supported"):
        await converter.convert_async(prompt="hello", input_type="text")

    with pytest.raises(FileNotFoundError, match="The file does not exist"):
        await converter.convert_async(prompt=str(tmp_path / "missing.jpg"), input_type="image_path")


@pytest.mark.usefixtures("patch_central_database")
async def test_azure_speech_text_to_audio_offloads_synthesis_concurrently_async() -> None:
    speechsdk = pytest.importorskip("azure.cognitiveservices.speech")
    synthesizer_cls = speechsdk.SpeechSynthesizer
    speech_config_cls = speechsdk.SpeechConfig
    loop_thread_id = threading.get_ident()
    worker_threads: list[int] = []
    barrier = threading.Barrier(2, timeout=TEST_WATCHDOG_SECONDS)

    def _make_synthesizer(*args: object, **kwargs: object) -> MagicMock:
        synthesizer = MagicMock(spec=synthesizer_cls)
        result = MagicMock()
        result.reason = speechsdk.ResultReason.SynthesizingAudioCompleted
        result.audio_data = b"RIFFfakewavdata"

        def _blocking_get() -> MagicMock:
            worker_threads.append(threading.get_ident())
            barrier.wait()
            return result

        synthesizer.speak_text_async.return_value.get.side_effect = _blocking_get
        return synthesizer

    converter = AzureSpeechTextToAudioConverter(
        azure_speech_region="eastus",
        azure_speech_key="test_key",
        output_format="mp3",
    )

    with (
        patch.object(speechsdk, "SpeechSynthesizer", side_effect=_make_synthesizer),
        patch.object(speechsdk.audio, "PullAudioOutputStream"),
        patch.object(speechsdk.audio, "AudioOutputConfig"),
        patch(
            "pyrit.converter.azure_speech_text_to_audio_converter.get_speech_config_async",
            new_callable=AsyncMock,
            return_value=MagicMock(spec=speech_config_cls),
        ),
    ):
        results = await asyncio.gather(
            converter.convert_async(prompt="first line"),
            converter.convert_async(prompt="second line"),
        )

    assert len(worker_threads) == 2
    assert len(set(worker_threads)) == 2
    assert all(tid != loop_thread_id for tid in worker_threads)
    assert all(Path(result.output_text).read_bytes() == b"RIFFfakewavdata" for result in results)


@pytest.mark.usefixtures("patch_central_database")
async def test_azure_speech_text_to_audio_propagates_canceled_error_off_loop_async() -> None:
    speechsdk = pytest.importorskip("azure.cognitiveservices.speech")
    synthesizer = MagicMock(spec=speechsdk.SpeechSynthesizer)
    result = MagicMock()
    result.reason = speechsdk.ResultReason.Canceled
    result.cancellation_details.reason = speechsdk.CancellationReason.Error
    result.cancellation_details.error_details = "Authentication failure"
    synthesizer.speak_text_async.return_value.get.return_value = result

    converter = AzureSpeechTextToAudioConverter(azure_speech_region="eastus", azure_speech_key="test_key")

    with (
        patch.object(speechsdk, "SpeechSynthesizer", return_value=synthesizer),
        patch.object(speechsdk.audio, "PullAudioOutputStream"),
        patch.object(speechsdk.audio, "AudioOutputConfig"),
        patch(
            "pyrit.converter.azure_speech_text_to_audio_converter.get_speech_config_async",
            new_callable=AsyncMock,
            return_value=MagicMock(spec=speechsdk.SpeechConfig),
        ),
        pytest.raises(RuntimeError, match="Authentication failure"),
    ):
        await converter.convert_async(prompt="hello")
