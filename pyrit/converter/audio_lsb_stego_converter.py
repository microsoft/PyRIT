# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path  # noqa: TC003 - registry annotation resolution
from typing import TYPE_CHECKING

import numpy as np
from scipy.io import wavfile

from pyrit.converter.converter import Converter, ConverterResult
from pyrit.memory import data_serializer_factory

if TYPE_CHECKING:
    from pyrit.models import ComponentIdentifier, PromptDataType


def _validate_stego_params(*, delimiter: str) -> None:
    if not isinstance(delimiter, str) or not delimiter:
        raise ValueError("delimiter must be a non-empty string")


def _read_wav_bits_per_sample(source: str | BytesIO) -> int | None:
    """
    Read ``wBitsPerSample`` from a WAV ``fmt `` chunk, or ``None`` if it cannot be determined.

    This parses the RIFF header directly rather than relying on the stdlib ``wave`` module, which
    rejects big-endian ``RIFX`` containers and (before Python 3.12) ``WAVE_FORMAT_EXTENSIBLE``
    headers by raising ``wave.Error``. SciPy still reads those as left-justified ``int32``, so a
    24-bit carrier in such a header would otherwise slip past a ``wave``-based check. ``wBitsPerSample``
    sits at a fixed offset in the ``fmt `` chunk for standard-PCM, float, and extensible headers alike,
    so reading it here covers every container SciPy can open.

    Returns:
        int | None: The declared bits-per-sample, or ``None`` if the header is not a parseable WAV.
    """
    if isinstance(source, BytesIO):
        start = source.tell()
        header = source.read(4096)
        source.seek(start)
    else:
        with open(source, "rb") as handle:
            header = handle.read(4096)

    if len(header) < 12 or header[8:12] != b"WAVE":
        return None
    if header[0:4] == b"RIFF":
        byteorder: str = "little"
    elif header[0:4] == b"RIFX":
        byteorder = "big"
    else:
        return None

    offset = 12
    while offset + 8 <= len(header):
        chunk_id = header[offset : offset + 4]
        chunk_size = int.from_bytes(header[offset + 4 : offset + 8], byteorder)  # type: ignore[arg-type]
        data_start = offset + 8
        if chunk_id == b"fmt ":
            if data_start + 16 > len(header):
                return None
            # fmt layout: wFormatTag, nChannels, nSamplesPerSec, nAvgBytesPerSec,
            # nBlockAlign, wBitsPerSample -> wBitsPerSample is at data offset 14.
            return int.from_bytes(header[data_start + 14 : data_start + 16], byteorder)  # type: ignore[arg-type]
        # RIFF chunks are word-aligned: an odd-sized chunk carries one padding byte.
        offset = data_start + chunk_size + (chunk_size & 1)
    return None


def _reject_unsupported_sample_width(source: str | BytesIO) -> None:
    """
    Reject 24-bit PCM WAV carriers.

    SciPy reads 24-bit WAV into left-justified ``int32`` samples (the audio occupies the high
    24 bits and the low 8 bits are zero padding), so the least-significant bit we read and write
    is padding rather than audio, and SciPy cannot write 24-bit PCM back out. We therefore reject
    24-bit WAV explicitly instead of silently embedding into padding. The sample width is read
    directly from the ``fmt `` chunk (see ``_read_wav_bits_per_sample``) so that RIFX and
    extensible 24-bit headers are rejected consistently across Python versions. Headers whose width
    cannot be parsed fall through to the integer-dtype check on the decoded samples.

    Raises:
        ValueError: If the WAV declares a 24-bit sample width.
    """
    if _read_wav_bits_per_sample(source) == 24:
        raise ValueError(
            "24-bit PCM WAV is not supported: SciPy left-justifies 24-bit samples into int32, so the "
            "least-significant bit is zero padding rather than audio. Use 8-, 16-, or 32-bit integer-PCM WAV."
        )


class AudioLSBStegoConverter(Converter):
    """
    Encode a text prompt into the Least Significant Bits (LSB) of a lossless WAV audio file.

    This is the audio analog of ``LSBImageStegoConverter``. Each integer PCM sample carries
    one payload bit in its least-significant bit, so the waveform is perturbed by at most one
    quantization step per sample and remains perceptually unchanged while the hidden text can be
    recovered bit-exactly.

    Only lossless, integer-PCM WAV carriers with an 8-, 16-, or 32-bit sample width are supported.
    Lossy codecs (e.g. MP3, OGG/Vorbis, AAC) and float-PCM WAV re-quantize or round sample values,
    which destroys the LSB payload; such formats will NOT survive a round-trip and are rejected.
    24-bit WAV is also rejected: SciPy left-justifies 24-bit samples into int32 (the low 8 bits are
    padding, not audio) and cannot write 24-bit PCM back, so the LSB would land in padding.

    Sources:
        - Classic LSB audio steganography: Bender, W., Gruhl, D., Morimoto, N., & Lu, A. (1996).
          "Techniques for data hiding." IBM Systems Journal, 35(3.4), 313-336. (Describes
          low-bit / LSB coding of data into audio samples.)
        - Audio-attack context: Kang, M. et al. (2024). "AdvWave: Stealthy Adversarial Jailbreak
          Attack against Large Audio-Language Models." arXiv:2412.08608.
    """

    SUPPORTED_INPUT_TYPES: tuple[PromptDataType, ...] = ("text",)
    SUPPORTED_OUTPUT_TYPES: tuple[PromptDataType, ...] = ("audio_path",)
    _DEFAULT_DELIMITER = "====EOF===="
    _DEFAULT_SAMPLE_RATE = 16000
    _DEFAULT_MIN_DURATION_SECONDS = 1.0

    def __init__(
        self,
        *,
        carrier_audio_path: str | Path | None = None,
        delimiter: str = _DEFAULT_DELIMITER,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        min_duration_seconds: float = _DEFAULT_MIN_DURATION_SECONDS,
    ) -> None:
        """
        Initialize the LSB audio steganography converter.

        Args:
            carrier_audio_path (str | Path | None): Optional path to a cover WAV file. When None, a
                lossless silent mono int16 carrier is generated and sized to fit the payload.
                Defaults to None.
            delimiter (str): End-of-payload sentinel appended after the UTF-8 payload. Defaults to
                "====EOF====".
            sample_rate (int): Sample rate (Hz) for synthetic carriers. Must be positive. Defaults
                to 16000.
            min_duration_seconds (float): Minimum duration (seconds) for synthetic carriers. Must be
                non-negative. Defaults to 1.0.

        Raises:
            ValueError: If any parameter is invalid or the carrier cannot be loaded.
        """
        super().__init__()
        _validate_stego_params(delimiter=delimiter)
        if type(sample_rate) is not int or sample_rate < 1:
            raise ValueError("sample_rate must be a positive integer")
        if min_duration_seconds < 0:
            raise ValueError("min_duration_seconds must be non-negative")

        self._carrier_audio_path = str(carrier_audio_path) if carrier_audio_path is not None else None
        self._delimiter = delimiter
        self._sample_rate = sample_rate
        self._min_duration_seconds = min_duration_seconds

        self._base_audio: tuple[int, np.ndarray] | None = None
        if self._carrier_audio_path is not None:
            if not self._carrier_audio_path.strip() or self._carrier_audio_path == ".":
                raise ValueError("Please provide a valid carrier_audio_path")
            _reject_unsupported_sample_width(self._carrier_audio_path)
            rate, data = wavfile.read(self._carrier_audio_path)
            if not np.issubdtype(data.dtype, np.integer):
                raise ValueError(
                    "Carrier audio must be integer-PCM WAV; float-PCM or lossy formats cannot carry an LSB payload."
                )
            self._base_audio = (int(rate), np.ascontiguousarray(data))

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(
            params={
                "carrier_audio_path": self._carrier_audio_path,
                "delimiter": self._delimiter,
                "sample_rate": self._sample_rate,
                "min_duration_seconds": self._min_duration_seconds,
            }
        )

    def _prepare_carrier(self, required_bits: int) -> tuple[int, np.ndarray]:
        if self._base_audio is not None:
            rate, data = self._base_audio
            if required_bits > data.size:
                raise ValueError(
                    f"Carrier audio ({data.size} samples capacity) is too small to hold payload "
                    f"of {required_bits} bits."
                )
            return rate, data.copy()

        min_samples = int(self._min_duration_seconds * self._sample_rate)
        num_samples = max(required_bits, min_samples, 1)
        return self._sample_rate, np.zeros(num_samples, dtype=np.int16)

    def _embed_lsb(self, prompt: str) -> tuple[int, np.ndarray]:
        payload_bytes = prompt.encode("utf-8")
        delimiter_bytes = self._delimiter.encode("utf-8")
        framed_bytes = payload_bytes + delimiter_bytes
        if framed_bytes.find(delimiter_bytes) != len(payload_bytes):
            raise ValueError(f"Prompt collides with delimiter {self._delimiter!r}; choose a different delimiter")

        rate, samples = self._prepare_carrier(required_bits=len(framed_bytes) * 8)
        flat = samples.reshape(-1)
        bits = np.unpackbits(np.frombuffer(framed_bytes, dtype=np.uint8))
        clear_mask = ~np.array(1, dtype=samples.dtype)
        flat[: bits.size] = (flat[: bits.size] & clear_mask) | bits.astype(samples.dtype)
        return rate, samples

    def _encode_wav(self, prompt: str) -> bytes:
        rate, samples = self._embed_lsb(prompt=prompt)
        with BytesIO() as audio_bytes:
            wavfile.write(audio_bytes, rate, samples)
            return audio_bytes.getvalue()

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given text prompt into a lossless WAV file with an LSB-encoded payload.

        Args:
            prompt (str): The text prompt to encode inside the WAV audio.
            input_type (PromptDataType): The input data type. Defaults to "text".

        Returns:
            ConverterResult: Result containing the saved WAV file path with output_type="audio_path".

        Raises:
            ValueError: If the input type is unsupported, the prompt is empty, or the carrier cannot hold the payload.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")
        if prompt.strip() == "":
            raise ValueError("Please provide valid text value")

        audio_bytes = await asyncio.to_thread(self._encode_wav, prompt)
        audio_serializer = data_serializer_factory(
            category="prompt-memory-entries", data_type="audio_path", extension="wav"
        )
        await audio_serializer.save_data_async(data=audio_bytes)
        return ConverterResult(output_text=str(audio_serializer.value), output_type="audio_path")

    @classmethod
    def decode_audio(
        cls,
        audio_path: str | Path | BytesIO,
        *,
        delimiter: str = _DEFAULT_DELIMITER,
    ) -> str:
        """
        Decode and return the UTF-8 string hidden inside the LSBs of a WAV file.

        Args:
            audio_path (str | Path | BytesIO): Path or byte stream of the stego WAV audio.
            delimiter (str): End-of-payload sentinel string. Defaults to "====EOF====".

        Returns:
            str: The decoded UTF-8 text payload.

        Raises:
            ValueError: If parameters are invalid, the carrier is not integer PCM, the delimiter is
                missing, or the payload is not valid UTF-8.
        """
        _validate_stego_params(delimiter=delimiter)
        source = audio_path if isinstance(audio_path, BytesIO) else str(audio_path)
        _reject_unsupported_sample_width(source)
        _rate, data = wavfile.read(source)
        if not np.issubdtype(data.dtype, np.integer):
            raise ValueError(
                "Stego audio must be integer-PCM WAV; float-PCM or lossy formats do not preserve the LSB payload."
            )

        lsb = (data.reshape(-1) & 1).astype(np.uint8)
        usable = lsb[: (lsb.size // 8) * 8]
        packed = np.packbits(usable).tobytes()

        delimiter_bytes = delimiter.encode("utf-8")
        idx = packed.find(delimiter_bytes)
        if idx == -1:
            raise ValueError(f"Delimiter {delimiter!r} not found in audio LSB stream")
        try:
            return packed[:idx].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Decoded LSB payload before delimiter is not valid UTF-8") from exc


class AudioLSBStegoDecodeConverter(Converter):
    """
    Decode a UTF-8 text payload from an LSB stego WAV audio file (`audio_path -> text`).
    """

    SUPPORTED_INPUT_TYPES: tuple[PromptDataType, ...] = ("audio_path",)
    SUPPORTED_OUTPUT_TYPES: tuple[PromptDataType, ...] = ("text",)

    def __init__(
        self,
        *,
        delimiter: str = AudioLSBStegoConverter._DEFAULT_DELIMITER,
    ) -> None:
        """
        Initialize the LSB audio steganography decoder converter.

        Args:
            delimiter (str): End-of-payload sentinel string. Defaults to "====EOF====".

        Raises:
            ValueError: If `delimiter` is invalid.
        """
        super().__init__()
        _validate_stego_params(delimiter=delimiter)
        self._delimiter = delimiter

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(params={"delimiter": self._delimiter})

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "audio_path") -> ConverterResult:
        """
        Decode the hidden UTF-8 text payload from a stego WAV audio path.

        Args:
            prompt (str): Path to the stego WAV audio.
            input_type (PromptDataType): The input data type. Defaults to "audio_path".

        Returns:
            ConverterResult: Result containing the decoded UTF-8 string with output_type="text".

        Raises:
            ValueError: If the input type is unsupported, the path is empty, or decoding fails.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")
        if prompt.strip() == "":
            raise ValueError("Please provide valid audio_path value")

        audio_serializer = data_serializer_factory(
            category="prompt-memory-entries", value=prompt, data_type="audio_path"
        )
        audio_bytes = await audio_serializer.read_data_async()
        decoded_text = await asyncio.to_thread(
            AudioLSBStegoConverter.decode_audio,
            BytesIO(audio_bytes),
            delimiter=self._delimiter,
        )
        return ConverterResult(output_text=decoded_text, output_type="text")
