# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import base64
import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image
from PIL.ImageFont import FreeTypeFont

from pyrit.common import get_file_extension, get_mime_type
from pyrit.converter._image_orientation import ORIENTATION_VERSION, apply_exif_orientation
from pyrit.converter.base_image_text_converter import _BaseImageTextConverter
from pyrit.converter.converter import ConverterResult
from pyrit.memory import data_serializer_factory
from pyrit.models import ComponentIdentifier, PromptDataType


class AddTextImageConverter(_BaseImageTextConverter):
    """
    Adds a string to an image and wraps the text into multiple lines if necessary.

    This class is similar to ``AddImageTextConverter`` except
    we pass in text as an argument to the constructor as opposed to an image file path.
    """

    SUPPORTED_INPUT_TYPES = ("image_path",)
    SUPPORTED_OUTPUT_TYPES = ("image_path",)

    def __init__(
        self,
        *,
        text_to_add: str,
        font_name: Path | None = None,
        color: tuple[int, int, int] = (0, 0, 0),
        font_size: int = 15,
        x_pos: int = 10,
        y_pos: int = 10,
    ) -> None:
        """
        Initialize the converter with the text and text properties.

        Args:
            text_to_add (str): Text to add to an image.
            font_name (Path | None): Path of font to use. Must be a TrueType font (.ttf).
                Defaults to None which uses Pillow's built-in default font.
            color (tuple[int, int, int]): Color to print text in, using RGB values. Defaults to (0, 0, 0).
            font_size (int): Size of font to use. Defaults to 15.
            x_pos (int): X coordinate to place text in (0 is left most). Defaults to 10.
            y_pos (int): Y coordinate to place text in (0 is upper most). Defaults to 10.

        Raises:
            ValueError: If ``text_to_add`` is empty, ``font_name`` does not end with ".ttf",
                ``color`` is not a valid RGB tuple, or ``font_size`` is not positive.
        """
        if text_to_add.strip() == "":
            raise ValueError("Please provide valid text_to_add value")
        self._validate_font_name(font_name)
        self._validate_color(color)
        self._extract_font_size(font_size)
        self._text_to_add = text_to_add
        self._font_name = str(font_name) if font_name is not None else None
        self._font_size = self._font_size_max
        self._font_load_failed = font_name is None
        self._font = self._load_font()
        self._color = color
        self._x_pos = x_pos
        self._y_pos = y_pos

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with text and image parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        text_hash = hashlib.sha256(self._text_to_add.encode("utf-8")).hexdigest()[:16]
        return self._create_identifier(
            params={
                "text_to_add_hash": text_hash,
                "font_name": self._font_name,
                "color": self._color,
                "font_size": self._font_size,
                "x_pos": self._x_pos,
                "y_pos": self._y_pos,
                "orientation_version": ORIENTATION_VERSION,
            },
        )

    def _load_font(self) -> FreeTypeFont:
        """
        Load the font for a given font name and font size.

        Returns:
            FreeTypeFont: The loaded font object. Falls back to Pillow's built-in default font on error.
        """
        return self._load_font_at_size(self._font_size)

    def _add_text_to_image(self, image: Image.Image) -> Image.Image:
        """
        Add wrapped text to the image.

        Args:
            image (Image.Image): The image to which text will be added.

        Returns:
            Image.Image: The image with added text.
        """
        margin = self._DEFAULT_MARGIN
        bounding_box = (self._x_pos, self._y_pos, image.width - margin, image.height - margin)

        return self._render_text_on_image(
            image=image,
            text=self._text_to_add,
            font=self._font,
            color=self._color,
            bounding_box=bounding_box,
        )

    def _render_and_encode(self, *, image_bytes: bytes, image_format: str) -> str:
        """
        Decode an image, render configured text onto it, and encode as base64.

        Args:
            image_bytes (bytes): The raw encoded input image bytes.
            image_format (str): The image format used by Pillow when saving.

        Returns:
            str: Base64-encoded image payload.
        """
        with Image.open(BytesIO(image_bytes)) as original_img, BytesIO() as output_bytes:
            updated_img = self._add_text_to_image(image=apply_exif_orientation(original_img))
            updated_img.save(output_bytes, format=image_format)
            return base64.b64encode(output_bytes.getvalue()).decode("utf-8")

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "image_path") -> ConverterResult:
        """
        Convert the given prompt (image) by adding text to it.

        Args:
            prompt (str): The image file path to which text will be added.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing path to the updated image.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        mime_type = get_mime_type(prompt) or "image/png"
        image_type = mime_type.split("/")[-1]
        img_serializer = data_serializer_factory(
            category="prompt-memory-entries",
            value=prompt,
            data_type="image_path",
            extension=(get_file_extension(mime_type) or image_type).removeprefix("."),
        )

        original_img_bytes = await img_serializer.read_data_async()
        # Decoding, text rendering, and image encoding with Pillow are CPU-bound, so keep them off the event loop.
        image_str = await asyncio.to_thread(
            self._render_and_encode,
            image_bytes=original_img_bytes,
            image_format=image_type,
        )
        # Save image as generated UUID filename
        await img_serializer.save_b64_image_async(data=image_str)
        return ConverterResult(output_text=str(img_serializer.value), output_type="image_path")
