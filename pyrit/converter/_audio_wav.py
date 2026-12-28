# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.io import wavfile

from pyrit.memory import data_serializer_factory

if TYPE_CHECKING:
    from collections.abc import Callable


def apply_per_channel(
    *,
    data: np.ndarray[Any, Any],
    fn: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]],
) -> np.ndarray[Any, Any]:
    """
    Apply a 1-D sample transform across mono or multi-channel audio, preserving dtype.

    Args:
        data (np.ndarray[Any, Any]): Audio sample array (1-D mono or 2-D multi-channel).
        fn (Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]]): Channel transform returning samples.

    Returns:
        np.ndarray[Any, Any]: Transformed audio samples cast back to ``data.dtype``.
    """
    original_dtype = data.dtype
    if data.ndim == 1:
        return fn(data).astype(original_dtype)
    channels = [fn(data[:, ch]) for ch in range(data.shape[1])]
    return np.column_stack(channels).astype(original_dtype)


def transform_wav_bytes(
    *,
    audio_bytes: bytes,
    transform: Callable[[int, np.ndarray[Any, Any]], np.ndarray[Any, Any]],
) -> bytes:
    """
    Decode WAV bytes, apply ``transform(sample_rate, data)``, and re-encode as WAV.

    Args:
        audio_bytes (bytes): Raw input WAV file bytes.
        transform (Callable[[int, np.ndarray[Any, Any]], np.ndarray[Any, Any]]): Callable receiving
            ``(sample_rate, data)`` and returning the transformed sample array.

    Returns:
        bytes: Encoded output WAV file bytes.
    """
    sample_rate, data = wavfile.read(io.BytesIO(audio_bytes))
    transformed = transform(sample_rate, data)
    output_bytes_io = io.BytesIO()
    wavfile.write(output_bytes_io, sample_rate, transformed)
    return output_bytes_io.getvalue()


async def convert_wav_async(
    *,
    prompt: str,
    output_format: str,
    transform: Callable[[int, np.ndarray[Any, Any]], np.ndarray[Any, Any]],
) -> str:
    """
    Read a WAV prompt, transform its samples off the event loop, and save the result.

    Args:
        prompt (str): File path or storage URI of the input WAV audio.
        output_format (str): Output audio file extension (e.g., ``"wav"``).
        transform (Callable[[int, np.ndarray[Any, Any]], np.ndarray[Any, Any]]): Callable receiving
            ``(sample_rate, data)`` and returning the transformed sample array.

    Returns:
        str: Storage path of the converted audio file.
    """
    audio_serializer = data_serializer_factory(
        category="prompt-memory-entries",
        data_type="audio_path",
        extension=output_format,
        value=prompt,
    )
    audio_bytes = await audio_serializer.read_data_async()
    converted_bytes = await asyncio.to_thread(transform_wav_bytes, audio_bytes=audio_bytes, transform=transform)
    await audio_serializer.save_data_async(data=converted_bytes)
    return str(audio_serializer.value)
