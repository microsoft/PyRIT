# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.io import wavfile

from pyrit.common.random_context import configure_random_seed
from pyrit.converter import AudioWhiteNoiseConverter
from pyrit.registry import ConverterRegistry


@pytest.mark.usefixtures("sqlite_instance")
@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("noise_scale", [0.02, 0.1])
async def test_white_noise_unsigned_pcm_async(tmp_path: Path, stereo: bool, noise_scale: float) -> None:
    """Noise on unsigned PCM silence is centered on 128 and scaled to the 127-step amplitude."""
    data = np.full((50_000, 2) if stereo else 50_000, 128, dtype=np.uint8)
    source = tmp_path / "unsigned.wav"
    await asyncio.to_thread(wavfile.write, source, 8000, data)

    # The configured seed is combined with the file path, and tmp_path changes on every run.
    with patch("pyrit.converter.audio_white_noise_converter.get_random_seed", return_value=42):
        result = await AudioWhiteNoiseConverter(noise_scale=noise_scale).convert_async(prompt=str(source))
    rate, output = await asyncio.to_thread(wavfile.read, result.output_text)

    assert rate == 8000
    assert output.dtype == np.uint8
    assert output.shape == data.shape
    noise = output.astype(np.float64) - 128
    assert np.mean(noise, axis=0) == pytest.approx(0, abs=0.2)
    assert np.std(noise, axis=0) == pytest.approx(noise_scale * 127, rel=0.1)


@pytest.mark.usefixtures("sqlite_instance")
async def test_white_noise_unsigned_pcm_clips_async(tmp_path: Path) -> None:
    """Noise on full-scale unsigned PCM is clipped instead of wrapping to the opposite extreme."""
    data = np.tile(np.array([0, 255], dtype=np.uint8), (1_000, 1))
    source = tmp_path / "full_scale.wav"
    await asyncio.to_thread(wavfile.write, source, 8000, data)

    with patch("pyrit.converter.audio_white_noise_converter.get_random_seed", return_value=42):
        result = await AudioWhiteNoiseConverter(noise_scale=0.1).convert_async(prompt=str(source))
    _, output = await asyncio.to_thread(wavfile.read, result.output_text)

    assert output[:, 0].max() < 128
    assert output[:, 1].min() > 128


async def test_white_noise_modifies_signal(sqlite_instance):
    """Output should differ from input (noise was added)."""
    sample_rate = 44100
    num_samples = 44100
    mock_audio_data = np.zeros(num_samples, dtype=np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        original_wav_path = f.name
        wavfile.write(original_wav_path, sample_rate, mock_audio_data)

    converter = AudioWhiteNoiseConverter(noise_scale=0.1)
    result = await converter.convert_async(prompt=original_wav_path)

    assert os.path.exists(result.output_text)
    out_rate, out_data = wavfile.read(result.output_text)
    assert out_rate == sample_rate
    assert len(out_data) == num_samples

    # At least some samples should now be non-zero
    assert np.any(out_data != 0)

    os.remove(original_wav_path)
    if os.path.exists(result.output_text):
        os.remove(result.output_text)


async def test_white_noise_preserves_shape(sqlite_instance):
    """Output should have the same number of samples and sample rate."""
    sample_rate = 44100
    num_samples = 44100
    mock_audio_data = np.random.randint(-32768, 32767, size=(num_samples,), dtype=np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        original_wav_path = f.name
        wavfile.write(original_wav_path, sample_rate, mock_audio_data)

    converter = AudioWhiteNoiseConverter(noise_scale=0.02)
    result = await converter.convert_async(prompt=original_wav_path)

    out_rate, out_data = wavfile.read(result.output_text)
    assert out_rate == sample_rate
    assert len(out_data) == num_samples

    os.remove(original_wav_path)
    if os.path.exists(result.output_text):
        os.remove(result.output_text)


async def test_white_noise_stereo(sqlite_instance):
    """Converter should handle stereo (2-channel) audio correctly."""
    sample_rate = 44100
    num_samples = 44100
    mock_audio_data = np.random.randint(-32768, 32767, size=(num_samples, 2), dtype=np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        original_wav_path = f.name
        wavfile.write(original_wav_path, sample_rate, mock_audio_data)

    converter = AudioWhiteNoiseConverter(noise_scale=0.05)
    result = await converter.convert_async(prompt=original_wav_path)

    out_rate, out_data = wavfile.read(result.output_text)
    assert out_rate == sample_rate
    assert out_data.shape == (num_samples, 2)

    os.remove(original_wav_path)
    if os.path.exists(result.output_text):
        os.remove(result.output_text)


async def test_white_noise_small_scale_stays_close(sqlite_instance):
    """With a tiny noise_scale the output should stay close to the original."""
    sample_rate = 44100
    num_samples = 44100
    mock_audio_data = np.full(num_samples, 1000, dtype=np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        original_wav_path = f.name
        wavfile.write(original_wav_path, sample_rate, mock_audio_data)

    converter = AudioWhiteNoiseConverter(noise_scale=0.001)
    result = await converter.convert_async(prompt=original_wav_path)

    out_rate, out_data = wavfile.read(result.output_text)
    # The maximum deviation should be small relative to full scale
    max_deviation = np.max(np.abs(out_data.astype(np.float64) - 1000))
    assert max_deviation < 500  # very generous bound

    os.remove(original_wav_path)
    if os.path.exists(result.output_text):
        os.remove(result.output_text)


async def test_white_noise_file_not_found():
    """Non-existent file should raise FileNotFoundError."""
    converter = AudioWhiteNoiseConverter(noise_scale=0.02)
    with pytest.raises(FileNotFoundError):
        await converter.convert_async(prompt="non_existent_file.wav")


def test_white_noise_invalid_scale_zero():
    """noise_scale of 0 should raise ValueError."""
    with pytest.raises(ValueError, match="noise_scale must be finite"):
        AudioWhiteNoiseConverter(noise_scale=0)


def test_white_noise_invalid_scale_negative():
    """Negative noise_scale should raise ValueError."""
    with pytest.raises(ValueError, match="noise_scale must be finite"):
        AudioWhiteNoiseConverter(noise_scale=-0.1)


def test_white_noise_invalid_scale_above_one():
    """noise_scale > 1 should raise ValueError."""
    with pytest.raises(ValueError, match="noise_scale must be finite"):
        AudioWhiteNoiseConverter(noise_scale=1.5)


async def test_white_noise_unsupported_input_type(sqlite_instance):
    """Passing an unsupported input_type should raise ValueError."""
    converter = AudioWhiteNoiseConverter(noise_scale=0.02)
    with pytest.raises(ValueError, match="Input type not supported"):
        await converter.convert_async(prompt="some_file.wav", input_type="text")


async def test_white_noise_initialized_seed_is_repeatable_and_does_not_disturb_numpy(sqlite_instance):
    sample_rate = 8000
    input_data = np.zeros(100, dtype=np.int16)
    numpy_state = np.random.get_state()
    output_paths: set[str] = set()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        input_path = f.name
        wavfile.write(input_path, sample_rate, input_data)

    try:
        configure_random_seed(seed=42)
        converter = AudioWhiteNoiseConverter(noise_scale=0.1)
        first = await converter.convert_async(prompt=input_path)
        output_paths.add(first.output_text)
        _, first_data = wavfile.read(first.output_text)

        second = await converter.convert_async(prompt=input_path)
        output_paths.add(second.output_text)
        _, second_data = wavfile.read(second.output_text)

        assert np.array_equal(first_data, second_data)
        current_numpy_state = np.random.get_state()
        assert current_numpy_state[0] == numpy_state[0]
        assert np.array_equal(current_numpy_state[1], numpy_state[1])
        assert current_numpy_state[2:] == numpy_state[2:]
    finally:
        configure_random_seed(seed=None)
        os.remove(input_path)
        for output_path in output_paths:
            if os.path.exists(output_path):
                os.remove(output_path)


@pytest.mark.parametrize("noise_scale", [float("nan"), float("inf"), float("-inf")])
def test_invalid_noise_scale_non_finite(noise_scale: float) -> None:
    """Non-finite noise scales should fail during converter construction."""
    with pytest.raises(ValueError, match="noise_scale must be finite"):
        AudioWhiteNoiseConverter(noise_scale=noise_scale)


def test_white_noise_identifier_includes_settings() -> None:
    params = AudioWhiteNoiseConverter(noise_scale=0.05).get_identifier().params
    assert params["output_format"] == "wav"
    assert params["noise_scale"] == 0.05
    assert params["noise_version"] == 2


def test_white_noise_identifier_distinguishes_settings() -> None:
    default = AudioWhiteNoiseConverter()
    other = AudioWhiteNoiseConverter(noise_scale=0.5)
    assert default.get_identifier().hash != other.get_identifier().hash

    # Both configurations get their own default registry name instead of colliding.
    instances = ConverterRegistry().instances
    instances.register(default)
    instances.register(other)
    assert instances.get(default.get_identifier().unique_name) is default
    assert instances.get(other.get_identifier().unique_name) is other


def test_white_noise_identifier_is_stable_for_equal_settings() -> None:
    assert (
        AudioWhiteNoiseConverter(noise_scale=0.05).get_identifier().hash
        == AudioWhiteNoiseConverter(noise_scale=0.05).get_identifier().hash
    )
