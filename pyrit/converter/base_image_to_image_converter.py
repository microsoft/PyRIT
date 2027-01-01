# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from pyrit.common._image_url_downloader import _download_image_from_url_async
from pyrit.converter._image_orientation import ORIENTATION_VERSION, apply_exif_orientation
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.memory import data_serializer_factory
from pyrit.models import ComponentIdentifier, PromptDataType

logger = logging.getLogger(__name__)


def _convert_float_image_to_i16(image: Image.Image) -> Image.Image:
    """
    Convert a float-mode (``F``) image to ``I;16`` for PNG, which has no float mode.

    Pixels are truncated toward zero and clipped to PNG's 16-bit range. Pillow's own
    ``F`` -> ``I`` conversion overflows above 2**31 and maps NaN to the integer minimum,
    so the clip happens on the float values: infinities saturate to the range bounds
    and NaN becomes 0.

    Args:
        image (PIL.Image.Image): The float-mode image.

    Returns:
        PIL.Image.Image: The image in ``I;16`` mode.
    """
    pixels = np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=65535.0, neginf=0.0)
    return Image.fromarray(np.clip(pixels, 0.0, 65535.0).astype(np.uint16))


class BaseImageToImageConverter(Converter, ABC):
    """
    Abstract base class for image converters that apply a transformation to an image.

    Handles common image I/O logic: reading from file or URL, format resolution,
    JPEG transparency handling, saving to storage, and extension mapping.
    Subclasses only need to implement ``_apply_transform`` with their specific
    PIL operation.

    When converting images with transparency (alpha channel) to JPEG format, the converter
    automatically composites the transparent areas onto a white background.
    CMYK images converted to PNG use RGB pixels without the incompatible source ICC profile.
    Integer-mode and float-mode images saved as PNG are clipped to the format's 16-bit range
    (float pixels are truncated toward zero, and NaN becomes 0).
    A photo with an EXIF orientation is turned upright first, because the output has no EXIF data.

    Supported input types:
    File paths to any image that PIL can open (or URLs pointing to such images):
    https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#fully-supported-formats

    Supported output formats:
    JPEG, PNG, or WEBP. If not specified, defaults to JPEG.
    """

    SUPPORTED_INPUT_TYPES = ("image_path", "url")
    SUPPORTED_OUTPUT_TYPES = ("image_path",)
    SUPPORTED_FORMATS: tuple[str, ...] = ("JPEG", "PNG", "WEBP")

    def __init__(self, *, output_format: Literal["JPEG", "PNG", "WEBP"] | None = None) -> None:
        """
        Initialize with the specified output format.

        Args:
            output_format (Literal["JPEG", "PNG", "WEBP"] | None): Output image format.
                Must be one of 'JPEG', 'PNG', or 'WEBP'.
                If None, keeps original format (if supported), otherwise defaults to JPEG.

        Raises:
            ValueError: If unsupported output format is specified.
        """
        if output_format and output_format not in self.SUPPORTED_FORMATS:
            raise ValueError("Output format must be one of 'JPEG', 'PNG', or 'WEBP'")
        self._output_format = output_format

    def _create_identifier(
        self,
        *,
        params: dict[str, Any] | None = None,
        converter_target: ComponentIdentifier | None = None,
        sub_converter: ComponentIdentifier | None = None,
    ) -> ComponentIdentifier:
        """
        Construct the converter identifier, adding the orientation version that every image converter shares.

        Args:
            params (dict[str, Any] | None): Additional behavioral parameters from the subclass.
            converter_target (ComponentIdentifier | None): The target an LLM-backed converter calls.
            sub_converter (ComponentIdentifier | None): A nested converter a composite wraps.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return super()._create_identifier(
            params={**(params or {}), "orientation_version": ORIENTATION_VERSION},
            converter_target=converter_target,
            sub_converter=sub_converter,
        )

    @abstractmethod
    def _apply_transform(self, image: Image.Image) -> Image.Image:
        """
        Apply the specific image transformation.

        Subclasses must implement this method with their PIL operation.
        The image passed in is already prepared for the target format
        (e.g., converted to RGB for JPEG). The returned image must be
        saveable in the resolved output format.

        Args:
            image (PIL.Image.Image): The image to transform.

        Returns:
            PIL.Image.Image: The transformed image.
        """

    def _resolve_output_format(self, original_format: str) -> str:
        """
        Determine the output format based on the original format and configured output format.

        Args:
            original_format (str): The original format of the image.

        Returns:
            str: The resolved output format (uppercase).
        """
        original_upper = original_format.upper()
        return self._output_format or (original_upper if original_upper in self.SUPPORTED_FORMATS else "JPEG")

    def _prepare_image_for_jpeg(self, image: Image.Image) -> Image.Image:
        """
        Prepare an image for JPEG output by handling transparency and converting to RGB.

        Args:
            image (PIL.Image.Image): The image to prepare.

        Returns:
            PIL.Image.Image: The prepared RGB image.
        """
        if image.has_transparency_data:
            image = image.convert("RGBA")
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[-1])
            return background
        return image.convert("RGB")

    @staticmethod
    def _convert_to_rgb_or_rgba(image: Image.Image) -> Image.Image:
        """
        Convert an image to RGB, or RGBA when it has transparency, unless it already is one of them.

        An RGB image with a transparent color key counts as having transparency: it is converted
        to RGBA so the color key becomes an alpha channel that transforms cannot silently drop.

        Args:
            image (PIL.Image.Image): The image to convert.

        Returns:
            PIL.Image.Image: The image in RGB or RGBA mode.
        """
        if image.mode == "RGBA" or (image.mode == "RGB" and not image.has_transparency_data):
            return image
        return image.convert("RGBA" if image.has_transparency_data else "RGB")

    def _decode_and_transform(self, image_bytes: bytes) -> tuple[bytes, str]:
        """
        Decode the source image and apply the transformation.

        Args:
            image_bytes (bytes): The encoded source image.

        Returns:
            tuple[bytes, str]: The transformed image bytes and the output format.
        """
        original_img = Image.open(BytesIO(image_bytes))
        transformed, output_format = self._transform_image(
            image=apply_exif_orientation(original_img), original_format=original_img.format or "JPEG"
        )
        return transformed.getvalue(), output_format

    def _transform_image(self, *, image: Image.Image, original_format: str) -> tuple[BytesIO, str]:
        """
        Resolve format, prepare the image, apply the transform, and save to a buffer.

        Args:
            image (PIL.Image.Image): The source image.
            original_format (str): The original format of the image.

        Returns:
            tuple[BytesIO, str]: The transformed image bytes and the output format.
        """
        output_format = self._resolve_output_format(original_format)

        if output_format == "JPEG":
            image = self._prepare_image_for_jpeg(image)
        elif output_format == "PNG" and image.mode == "CMYK":
            image = self._convert_to_rgb_or_rgba(image)
            image.info.pop("icc_profile", None)

        transformed = self._apply_transform(image)
        if output_format == "PNG" and transformed.mode == "F":
            transformed = _convert_float_image_to_i16(transformed)
        if output_format == "PNG" and transformed.mode == "I":
            transformed = transformed.convert("I;16")
        buffer = BytesIO()
        transformed.save(buffer, output_format)
        return buffer, output_format

    async def _read_image_from_url_async(self, url: str) -> bytes:
        """
        Download data from a URL and return the content as bytes.

        Args:
            url (str): The URL to download the image from.

        Returns:
            bytes: The content of the image as bytes.

        Raises:
            RuntimeError: If there is an error during the download process.
        """
        return await _download_image_from_url_async(url)

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "image_path") -> ConverterResult:
        """
        Convert the given prompt (image) by applying the configured transformation.

        Args:
            prompt (str): The image file path or URL pointing to the image.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the path to the transformed image.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError(f"Input type '{input_type}' not supported")
        if input_type == "url" and urlparse(prompt).scheme not in ("http", "https"):
            raise ValueError(f"Invalid URL: {prompt}. Must start with 'http://' or 'https://'")

        img_serializer = data_serializer_factory(category="prompt-memory-entries", value=prompt, data_type="image_path")

        original_img_bytes = (
            await self._read_image_from_url_async(prompt)
            if input_type == "url"
            else await img_serializer.read_data_async()
        )
        # Decoding, transforming and re-encoding an image is CPU-bound, so keep it off the event loop.
        transformed_bytes, output_format = await asyncio.to_thread(self._decode_and_transform, original_img_bytes)
        img_serializer.file_extension = output_format.lower()

        await img_serializer.save_data_async(data=transformed_bytes)

        return ConverterResult(output_text=str(img_serializer.value), output_type="image_path")
