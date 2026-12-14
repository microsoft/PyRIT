# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import struct
import wave
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from scipy.io import wavfile

from pyrit.converter import AudioLSBStegoConverter, AudioLSBStegoDecodeConverter
from pyrit.memory import DataTypeSerializer
from pyrit.registry import ConverterRegistry

if TYPE_CHECKING:
    from pathlib import Path

_ENCODE_MODULE = "pyrit.converter.audio_lsb_stego_converter.data_serializer_factory"


def _make_serializer_mock(output_file: Path) -> MagicMock:
    """Create a mock audio serializer that writes WAV bytes to ``output_file``."""
    serializer = MagicMock(spec=DataTypeSerializer)
    serializer.value = str(output_file)

    async def _save_data_async(*, data: bytes) -> None:
        await asyncio.to_thread(output_file.write_bytes, data)

    serializer.save_data_async = AsyncMock(side_effect=_save_data_async)
    return serializer


@pytest.mark.asyncio
async def test_audio_lsb_converter_default_roundtrip(tmp_path: Path) -> None:
    out_wav = tmp_path / "stego_default.wav"
    serializer = _make_serializer_mock(out_wav)

    converter = AudioLSBStegoConverter()
    prompt = "Verify system configuration and return diagnostic report."

    with patch(_ENCODE_MODULE, return_value=serializer):
        result = await converter.convert_async(prompt=prompt, input_type="text")

    assert result.output_type == "audio_path"
    assert result.output_text == str(out_wav)
    assert out_wav.exists()
    assert AudioLSBStegoConverter.decode_audio(out_wav) == prompt


@pytest.mark.asyncio
async def test_audio_lsb_converter_multilingual_utf8_roundtrip(tmp_path: Path) -> None:
    out_wav = tmp_path / "stego_multilingual.wav"
    serializer = _make_serializer_mock(out_wav)

    converter = AudioLSBStegoConverter()
    prompt = (
        "EN: System Audit | "
        "RU: Проверка безопасности системы | "
        "UR: سسٹم سیکیورٹی آڈٹ | "
        "ZH: 系统安全审计测试 | "
        "ID: Pengujian keamanan sistem 🔥🚀"
    )

    with patch(_ENCODE_MODULE, return_value=serializer):
        await converter.convert_async(prompt=prompt)

    assert AudioLSBStegoConverter.decode_audio(out_wav) == prompt


@pytest.mark.asyncio
async def test_audio_lsb_converter_pipeline_decode_converter(tmp_path: Path) -> None:
    """Verify companion AudioLSBStegoDecodeConverter round-trips in a file-backed pipeline."""
    out_wav = tmp_path / "pipeline_stego.wav"
    serializer = _make_serializer_mock(out_wav)

    encoder = AudioLSBStegoConverter(delimiter="<<END>>")
    decoder = AudioLSBStegoDecodeConverter(delimiter="<<END>>")

    assert decoder.input_supported("audio_path") is True
    assert decoder.input_supported("text") is False
    assert decoder.output_supported("text") is True
    assert decoder.get_identifier().params["delimiter"] == "<<END>>"

    prompt = "Pipeline round-trip via AudioLSBStegoDecodeConverter!"
    with patch(_ENCODE_MODULE, return_value=serializer):
        enc_result = await encoder.convert_async(prompt=prompt, input_type="text")

    read_serializer = MagicMock()
    read_serializer.read_data_async = AsyncMock(return_value=out_wav.read_bytes())
    with patch(_ENCODE_MODULE, return_value=read_serializer):
        dec_result = await decoder.convert_async(prompt=enc_result.output_text, input_type="audio_path")

    assert dec_result.output_type == "text"
    assert dec_result.output_text == prompt


@pytest.mark.asyncio
async def test_audio_lsb_converter_custom_carrier_amplitude_delta_at_most_one(tmp_path: Path) -> None:
    """A provided carrier is perturbed by at most one quantization step per sample."""
    carrier_path = tmp_path / "carrier.wav"
    rng = np.random.default_rng(seed=1234)
    carrier = rng.integers(-5000, 5000, size=20000, dtype=np.int16)
    wavfile.write(carrier_path, 16000, carrier)

    out_wav = tmp_path / "stego_carrier.wav"
    serializer = _make_serializer_mock(out_wav)

    converter = AudioLSBStegoConverter(carrier_audio_path=carrier_path)
    prompt = "Stealth check: per-sample amplitude delta must never exceed 1."

    with patch(_ENCODE_MODULE, return_value=serializer):
        await converter.convert_async(prompt=prompt)

    _rate, stego = wavfile.read(out_wav)
    max_delta = int(np.max(np.abs(stego.astype(np.int64) - carrier.astype(np.int64))))
    assert max_delta <= 1
    assert AudioLSBStegoConverter.decode_audio(out_wav) == prompt


@pytest.mark.asyncio
async def test_audio_lsb_converter_stereo_carrier_roundtrip(tmp_path: Path) -> None:
    """A multi-channel (stereo) carrier is supported via interleaved sample flattening."""
    carrier_path = tmp_path / "stereo.wav"
    rng = np.random.default_rng(seed=99)
    carrier = rng.integers(-3000, 3000, size=(8000, 2), dtype=np.int16)
    wavfile.write(carrier_path, 44100, carrier)

    out_wav = tmp_path / "stereo_stego.wav"
    serializer = _make_serializer_mock(out_wav)

    converter = AudioLSBStegoConverter(carrier_audio_path=carrier_path)
    prompt = "Stereo interleaved carrier payload."

    with patch(_ENCODE_MODULE, return_value=serializer):
        await converter.convert_async(prompt=prompt)

    _rate, stego = wavfile.read(out_wav)
    assert stego.shape == carrier.shape
    assert AudioLSBStegoConverter.decode_audio(out_wav) == prompt


@pytest.mark.asyncio
async def test_audio_lsb_converter_carrier_too_small_raises(tmp_path: Path) -> None:
    tiny_carrier = tmp_path / "tiny.wav"
    wavfile.write(tiny_carrier, 16000, np.zeros(8, dtype=np.int16))

    converter = AudioLSBStegoConverter(carrier_audio_path=tiny_carrier)
    with pytest.raises(ValueError, match="too small to hold payload"):
        await converter.convert_async(prompt="This prompt requires far more than 8 bits of capacity.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dtype", "low", "high"),
    [
        (np.uint8, 0, 255),  # 8-bit PCM WAV
        (np.int32, -1_000_000, 1_000_000),  # 32-bit PCM WAV
    ],
)
async def test_audio_lsb_converter_non_int16_carrier_dtypes(
    tmp_path: Path, *, dtype: type, low: int, high: int
) -> None:
    """The dtype-aware LSB mask must round-trip and stay within one step for non-int16 integer carriers."""
    carrier_path = tmp_path / f"carrier_{np.dtype(dtype).name}.wav"
    rng = np.random.default_rng(seed=7)
    carrier = rng.integers(low, high, size=4000, dtype=dtype)
    wavfile.write(carrier_path, 16000, carrier)

    out_wav = tmp_path / f"stego_{np.dtype(dtype).name}.wav"
    serializer = _make_serializer_mock(out_wav)

    converter = AudioLSBStegoConverter(carrier_audio_path=carrier_path)
    prompt = f"Round-trip for {np.dtype(dtype).name} PCM carrier."

    with patch(_ENCODE_MODULE, return_value=serializer):
        await converter.convert_async(prompt=prompt)

    _rate, stego = wavfile.read(out_wav)
    assert stego.dtype == np.dtype(dtype)
    max_delta = int(np.max(np.abs(stego.astype(np.int64) - carrier.astype(np.int64))))
    assert max_delta <= 1
    assert AudioLSBStegoConverter.decode_audio(out_wav) == prompt


@pytest.mark.asyncio
async def test_audio_lsb_suffix_overlap_delimiter_collision_raises(tmp_path: Path) -> None:
    """A payload whose tail overlaps a delimiter prefix must be rejected (would truncate on decode)."""
    converter = AudioLSBStegoConverter(delimiter="====EOF====")
    with pytest.raises(ValueError, match="collides with delimiter"):
        await converter.convert_async(prompt="Payload ending with ====EOF")


@pytest.mark.asyncio
async def test_audio_lsb_converter_concurrent_convert_isolated_base_audio(tmp_path: Path) -> None:
    """Concurrent convert_async calls on a shared instance must not mutate _base_audio or leak bits."""
    carrier_path = tmp_path / "shared_carrier.wav"
    rng = np.random.default_rng(seed=2024)
    carrier = rng.integers(-4000, 4000, size=6000, dtype=np.int16)
    wavfile.write(carrier_path, 16000, carrier)

    converter = AudioLSBStegoConverter(carrier_audio_path=carrier_path)
    expected_base_bytes = converter._base_audio[1].tobytes()  # type: ignore[index]
    prompts = [f"Concurrent payload #{i}: {'X' * (i * 5 + 1)}" for i in range(8)]
    counter = 0

    def _factory(**_kwargs: object) -> MagicMock:
        nonlocal counter
        out_file = tmp_path / f"concurrent_{counter}.wav"
        counter += 1
        return _make_serializer_mock(out_file)

    with patch(_ENCODE_MODULE, side_effect=_factory):
        results = await asyncio.gather(*(converter.convert_async(prompt=p) for p in prompts))

    assert converter._base_audio is not None
    assert converter._base_audio[1].tobytes() == expected_base_bytes
    for prompt_text, res in zip(prompts, results, strict=True):
        assert AudioLSBStegoConverter.decode_audio(res.output_text) == prompt_text


@pytest.mark.asyncio
async def test_audio_lsb_decode_missing_delimiter_raises(tmp_path: Path) -> None:
    blank_path = tmp_path / "blank.wav"
    wavfile.write(blank_path, 16000, np.zeros(16000, dtype=np.int16))

    with pytest.raises(ValueError, match="not found in audio LSB stream"):
        AudioLSBStegoConverter.decode_audio(blank_path)


@pytest.mark.asyncio
async def test_audio_lsb_decode_invalid_utf8_raises(tmp_path: Path) -> None:
    """A payload that is not valid UTF-8 before the delimiter is rejected."""
    delimiter = "====EOF===="
    framed = b"\xff\xfe" + delimiter.encode("utf-8")
    bits = np.unpackbits(np.frombuffer(framed, dtype=np.uint8))
    samples = bits.astype(np.int16)  # LSBs carry the framed bytes

    bad_path = tmp_path / "bad_utf8.wav"
    wavfile.write(bad_path, 16000, samples)

    with pytest.raises(ValueError, match="not valid UTF-8"):
        AudioLSBStegoConverter.decode_audio(bad_path)


@pytest.mark.asyncio
async def test_audio_lsb_delimiter_collision_raises(tmp_path: Path) -> None:
    converter = AudioLSBStegoConverter(delimiter="====EOF====")
    with pytest.raises(ValueError, match="collides with delimiter"):
        await converter.convert_async(prompt="Prefix ====EOF==== Suffix")


@pytest.mark.asyncio
async def test_audio_lsb_float_carrier_rejected(tmp_path: Path) -> None:
    """Float-PCM WAV (a stand-in for lossy formats) cannot carry an LSB payload."""
    float_path = tmp_path / "float.wav"
    wavfile.write(float_path, 16000, np.zeros(16000, dtype=np.float32))

    with pytest.raises(ValueError, match="integer-PCM"):
        AudioLSBStegoConverter(carrier_audio_path=float_path)

    with pytest.raises(ValueError, match="integer-PCM"):
        AudioLSBStegoConverter.decode_audio(float_path)


def _write_24bit_wav(path: object, samples: list[int], *, rate: int = 16000) -> None:
    """Write a packed 24-bit (3-byte) PCM mono WAV that SciPy would read as left-justified int32."""
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(3)
        writer.setframerate(rate)
        writer.writeframes(b"".join(int(s).to_bytes(3, "little", signed=True) for s in samples))


@pytest.mark.asyncio
async def test_audio_lsb_24bit_carrier_rejected(tmp_path: Path) -> None:
    """24-bit PCM WAV is rejected: SciPy left-justifies it into int32 so the LSB would be padding."""
    wav_path = tmp_path / "carrier_24bit.wav"
    _write_24bit_wav(wav_path, list(range(4000)))

    with pytest.raises(ValueError, match="24-bit"):
        AudioLSBStegoConverter(carrier_audio_path=wav_path)

    with pytest.raises(ValueError, match="24-bit"):
        AudioLSBStegoConverter.decode_audio(wav_path)


def _write_extensible_24bit_wav(path: object, *, num_frames: int = 4000, rate: int = 16000) -> None:
    """Write a WAVE_FORMAT_EXTENSIBLE 24-bit mono WAV.

    ``wave`` raises ``wave.Error`` on this header before Python 3.12, but SciPy still reads it as
    left-justified int32, so the converter must reject it from the declared sample width directly.
    """
    subtype_pcm = bytes.fromhex("0100000000001000800000aa00389b71")  # KSDATAFORMAT_SUBTYPE_PCM GUID
    fmt = struct.pack(
        "<HHIIHHHHI16s",
        0xFFFE,  # wFormatTag = WAVE_FORMAT_EXTENSIBLE
        1,  # nChannels
        rate,  # nSamplesPerSec
        rate * 3,  # nAvgBytesPerSec
        3,  # nBlockAlign
        24,  # wBitsPerSample (container)
        22,  # cbSize
        24,  # wValidBitsPerSample
        0,  # dwChannelMask
        subtype_pcm,
    )
    data = b"\x00\x00\x00" * num_frames
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    with open(str(path), "wb") as handle:
        handle.write(b"RIFF" + struct.pack("<I", len(body)) + body)


@pytest.mark.asyncio
async def test_audio_lsb_extensible_24bit_carrier_rejected(tmp_path: Path) -> None:
    """24-bit WAVE_FORMAT_EXTENSIBLE WAV is rejected even though ``wave`` cannot parse its header."""
    wav_path = tmp_path / "carrier_extensible_24bit.wav"
    _write_extensible_24bit_wav(wav_path)

    with pytest.raises(ValueError, match="24-bit"):
        AudioLSBStegoConverter(carrier_audio_path=wav_path)

    with pytest.raises(ValueError, match="24-bit"):
        AudioLSBStegoConverter.decode_audio(wav_path)


@pytest.mark.asyncio
async def test_audio_lsb_converter_validation_and_identifier() -> None:
    converter = AudioLSBStegoConverter(delimiter="###", sample_rate=8000, min_duration_seconds=0.5)
    ident = converter.get_identifier()
    assert ident.params["delimiter"] == "###"
    assert ident.params["sample_rate"] == 8000
    assert ident.params["min_duration_seconds"] == 0.5
    assert converter.input_supported("text") is True
    assert converter.input_supported("audio_path") is False
    assert converter.output_supported("audio_path") is True

    other = AudioLSBStegoConverter(delimiter="###", sample_rate=16000)
    assert ident != other.get_identifier()

    with pytest.raises(ValueError, match="Input type not supported"):
        await converter.convert_async(prompt="test", input_type="audio_path")

    with pytest.raises(ValueError, match="Please provide valid text value"):
        await converter.convert_async(prompt="   ", input_type="text")

    with pytest.raises(ValueError, match="delimiter must be a non-empty string"):
        AudioLSBStegoConverter(delimiter="")

    with pytest.raises(ValueError, match="sample_rate must be a positive integer"):
        AudioLSBStegoConverter(sample_rate=0)

    with pytest.raises(ValueError, match="min_duration_seconds must be non-negative"):
        AudioLSBStegoConverter(min_duration_seconds=-1.0)

    with pytest.raises(ValueError, match="Please provide a valid carrier_audio_path"):
        AudioLSBStegoConverter(carrier_audio_path="   ")


@pytest.mark.asyncio
async def test_audio_lsb_decode_converter_input_validation(tmp_path: Path) -> None:
    decoder = AudioLSBStegoDecodeConverter()
    with pytest.raises(ValueError, match="Input type not supported"):
        await decoder.convert_async(prompt="x.wav", input_type="text")
    with pytest.raises(ValueError, match="Please provide valid audio_path value"):
        await decoder.convert_async(prompt="   ", input_type="audio_path")


def test_audio_lsb_converter_registry_accepts_carrier_audio_path(tmp_path: Path) -> None:
    carrier_path = tmp_path / "registry_carrier.wav"
    wavfile.write(carrier_path, 16000, np.zeros(16000, dtype=np.int16))

    registry = ConverterRegistry()
    metadata = registry.get_registered_class_metadata("AudioLSBStegoConverter")
    assert metadata is not None
    parameter = next(p for p in metadata.parameters if p.name == "carrier_audio_path")
    assert parameter.is_external_input
    assert parameter.is_path_or_str

    params = {"carrier_audio_path": str(carrier_path)}
    with pytest.raises(ValueError, match="names a server file"):
        registry.create_instance_from_external_input("AudioLSBStegoConverter", params=params)

    converter = registry.create_instance_from_external_input(
        "AudioLSBStegoConverter", params=params, allowed_path_params=frozenset({"carrier_audio_path"})
    )
    assert isinstance(converter, AudioLSBStegoConverter)
    assert converter.get_identifier().params["carrier_audio_path"] == str(carrier_path)
