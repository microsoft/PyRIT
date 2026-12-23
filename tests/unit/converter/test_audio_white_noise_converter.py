# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import os
import tempfile

import numpy as np
import pytest
from scipy.io import wavfile

from pyrit.common.random_context import configure_random_seed
from pyrit.converter import AudioWhiteNoiseConverter
from pyrit.registry import ConverterRegistry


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


def test_white_noise_uint8_is_centred_on_midpoint_and_scaled_by_half_range() -> None:
    # Unsigned 8-bit silence is 128 and swings 127 either side, so noise_scale 0.1 is about 12.7 steps.
    converter = AudioWhiteNoiseConverter(noise_scale=0.1)
    silence = np.full(200_000, 128, dtype=np.uint8)
    noisy = converter._add_noise(data=silence, rng=np.random.default_rng(0))
    assert abs(float(noisy.mean()) - 128.0) < 0.2
    assert abs(float(noisy.std()) - 12.7) < 0.3
    # Samples are whole steps within the 8-bit range.
    assert np.all(noisy == np.round(noisy))
    assert noisy.min() >= 0 and noisy.max() <= 255


@pytest.mark.parametrize("dtype", [np.int16, np.int32])
def test_white_noise_signed_pcm_is_clipped_but_not_rounded(dtype: type[np.signedinteger]) -> None:
    info = np.iinfo(dtype)
    data = np.array([info.min, -1000, 0, 1000, info.max] * 100, dtype=dtype)
    converter = AudioWhiteNoiseConverter(noise_scale=0.1)

    noisy = converter._add_noise(data=data, rng=np.random.default_rng(0))

    noise = np.random.default_rng(0).normal(0, 0.1 * info.max, size=data.shape)
    np.testing.assert_array_equal(noisy, np.clip(data + noise, info.min, info.max))
