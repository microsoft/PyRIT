# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import math
from typing import Any, Literal

import numpy as np

from pyrit.common.random_context import get_random_seed
from pyrit.converter._audio_wav import apply_per_channel, convert_wav_async
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType

logger = logging.getLogger(__name__)


class AudioWhiteNoiseConverter(Converter):
    """
    Adds white noise to an audio file.

    White noise is generated and mixed into the original signal at a level
    controlled by the noise_scale parameter. The output preserves the original
    sample rate, bit depth, channel count, and number of samples.

    Unsigned 8-bit PCM is mixed around its silence midpoint of 128.
    """

    SUPPORTED_INPUT_TYPES = ("audio_path",)
    SUPPORTED_OUTPUT_TYPES = ("audio_path",)

    #: Accepted audio formats for conversion.
    AcceptedAudioFormats = Literal["wav"]

    def __init__(
        self,
        *,
        output_format: AcceptedAudioFormats = "wav",
        noise_scale: float = 0.02,
    ) -> None:
        """
        Initialize the converter with the white noise parameters.

        Args:
            output_format (str): The format of the audio file, defaults to "wav".
            noise_scale (float): Controls the amplitude of the added noise, expressed
                as a fraction of the signal's maximum possible value. For int16 audio
                the noise amplitude will be noise_scale * 32767, and for unsigned 8-bit
                audio noise_scale * 127. Must be finite, greater than 0, and at most 1.0.
                Defaults to 0.02.

        Raises:
            ValueError: If noise_scale is non-finite or not in (0, 1].
        """
        if not math.isfinite(noise_scale) or noise_scale <= 0 or noise_scale > 1.0:
            raise ValueError("noise_scale must be finite, greater than 0, and at most 1.0.")
        self._output_format = output_format
        self._noise_scale = noise_scale

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with audio white noise parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "output_format": self._output_format,
                "noise_scale": self._noise_scale,
                # Version 2 scales unsigned 8-bit noise by 127 around silence; earlier results record no version.
                "noise_version": 2,
            },
        )

    def _add_noise(
        self,
        *,
        data: np.ndarray[Any, Any],
        rng: np.random.Generator,
    ) -> np.ndarray[Any, Any]:
        """
        Add white noise to a 1-D audio signal.

        Args:
            data: 1-D numpy array of audio samples.
            rng: Operation-local NumPy random generator.

        Returns:
            numpy array with white noise added, same length and dtype as input.
        """
        midpoint = 128 if data.dtype == np.uint8 else 0
        centered_data = data.astype(np.float64) - midpoint

        # Determine the amplitude range based on dtype
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            max_val = float(info.max - midpoint)
        else:
            max_val = 1.0

        noise = rng.normal(0, self._noise_scale * max_val, size=data.shape)
        noisy = centered_data + noise

        # Clip to valid range
        if np.issubdtype(data.dtype, np.integer):
            noisy = np.clip(noisy, info.min - midpoint, info.max - midpoint)  # type: ignore[ty:possibly-unresolved-reference]

        # Casting to uint8 truncates toward 0, which is not silence there, so round first.
        if midpoint:
            noisy = np.rint(noisy) + midpoint

        return np.asarray(noisy)

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "audio_path") -> ConverterResult:
        """
        Convert the given audio file by adding white noise.

        Args:
            prompt (str): File path to the audio file to be converted.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the converted audio file path.

        Raises:
            ValueError: If the input type is not supported.
            Exception: If there is an error during the conversion process.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")
        try:
            rng = np.random.default_rng(get_random_seed(stream="white-noise"))
            audio_serializer_file = await convert_wav_async(
                prompt=prompt,
                output_format=self._output_format,
                transform=lambda _sample_rate, data: apply_per_channel(
                    data=data,
                    fn=lambda channel: self._add_noise(data=channel, rng=rng),
                ),
            )
            logger.info(
                "White noise (scale=%.4f) added to [%s], saved to [%s]",
                self._noise_scale,
                prompt,
                audio_serializer_file,
            )

        except Exception as e:
            logger.error("Failed to add white noise: %s", str(e))
            raise
        return ConverterResult(output_text=audio_serializer_file, output_type=input_type)
