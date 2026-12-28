# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy.io import wavfile

from pyrit.converter import (
    AudioEchoConverter,
    AudioSpeedConverter,
    AudioVolumeConverter,
    AudioWhiteNoiseConverter,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.usefixtures("sqlite_instance")
@pytest.mark.parametrize(
    ("converter_factory", "method_name"),
    [
        (lambda: AudioEchoConverter(delay=0.05, decay=0.5), "_apply_echo"),
        (lambda: AudioSpeedConverter(speed_factor=1.5), "_resample_audio"),
        (lambda: AudioVolumeConverter(volume_factor=1.5), "_apply_volume"),
        (lambda: AudioWhiteNoiseConverter(noise_scale=0.02), "_add_noise"),
    ],
)
async def test_audio_converters_offload_wav_processing_off_event_loop(
    tmp_path: Path,
    converter_factory: Any,
    method_name: str,
) -> None:
    """convert_async should decode, transform, and encode WAV audio on a worker thread."""
    source = tmp_path / "sample.wav"
    samples = np.array([1000, -1000, 500, -500] * 400, dtype=np.int16)
    await asyncio.to_thread(wavfile.write, source, 16000, samples)

    converter = converter_factory()
    event_loop_thread = threading.current_thread()
    worker_threads: list[threading.Thread] = []
    original = getattr(converter, method_name)

    def tracked(*args: Any, **kwargs: Any) -> Any:
        worker_threads.append(threading.current_thread())
        return original(*args, **kwargs)

    with patch.object(converter, method_name, side_effect=tracked):
        result = await converter.convert_async(prompt=str(source))

    assert result.output_type == "audio_path"
    assert len(worker_threads) == 1
    assert worker_threads[0] is not event_loop_thread

    out_rate, out_data = await asyncio.to_thread(wavfile.read, result.output_text)
    assert out_rate == 16000
    assert out_data.dtype == np.int16
    assert len(out_data) > 0


@pytest.mark.usefixtures("sqlite_instance")
async def test_audio_converters_support_concurrent_stereo_conversion(tmp_path: Path) -> None:
    """All four audio converters should safely run concurrently on stereo WAV inputs."""
    source = tmp_path / "stereo.wav"
    mono = np.array([1000, -1000, 500, -500] * 400, dtype=np.int16)
    stereo = np.column_stack((mono, mono[::-1]))
    await asyncio.to_thread(wavfile.write, source, 16000, stereo)

    converters = [
        AudioEchoConverter(delay=0.05, decay=0.5),
        AudioSpeedConverter(speed_factor=1.5),
        AudioVolumeConverter(volume_factor=0.5),
        AudioWhiteNoiseConverter(noise_scale=0.02),
    ]
    results = await asyncio.gather(*(converter.convert_async(prompt=str(source)) for converter in converters))

    assert len({res.output_text for res in results}) == 4
    for res in results:
        assert res.output_type == "audio_path"
        rate, data = await asyncio.to_thread(wavfile.read, res.output_text)
        assert rate == 16000
        assert data.dtype == np.int16
        assert data.ndim == 2
        assert data.shape[1] == 2
