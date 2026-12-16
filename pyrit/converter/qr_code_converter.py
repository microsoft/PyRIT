# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import asyncio

import segno

from pyrit.converter.converter import Converter, ConverterResult
from pyrit.memory import data_serializer_factory
from pyrit.models import ComponentIdentifier, PromptDataType


class QRCodeConverter(Converter):
    """Converts a text string to a QR code image."""

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("image_path",)

    def __init__(
        self,
        *,
        scale: int = 3,
        border: int = 4,
        dark_color: tuple[int, int, int] = (0, 0, 0),
        light_color: tuple[int, int, int] = (255, 255, 255),
        data_dark_color: tuple[int, int, int] | None = None,
        data_light_color: tuple[int, int, int] | None = None,
        finder_dark_color: tuple[int, int, int] | None = None,
        finder_light_color: tuple[int, int, int] | None = None,
        border_color: tuple[int, int, int] | None = None,
    ) -> None:
        """
        Initialize the converter with specified parameters for QR code generation.

        Args:
            scale (int, Optional): Scaling factor that determines the width/height in pixels of each
                black/white square (known as a "module") in the QR code. Defaults to 3.
            border (int, Optional): Controls how many modules thick the border should be.
                Defaults to recommended value of 4.
            dark_color (tuple, Optional): Sets color of dark modules, using RGB values.
                Defaults to black: (0, 0, 0).
            light_color (tuple, Optional): Sets color of light modules, using RGB values.
                Defaults to white: (255, 255, 255).
            data_dark_color (tuple, Optional): Sets color of dark data modules (the modules that actually
                stores the data), using RGB values. Defaults to ``dark_color``.
            data_light_color (tuple, Optional): Sets color of light data modules, using RGB values.
                Defaults to light_color.
            finder_dark_color (tuple, Optional): Sets dark module color of finder patterns (squares located in
                three corners), using RGB values. Defaults to ``dark_color``.
            finder_light_color (tuple, Optional): Sets light module color of finder patterns, using RGB values.
                Defaults to light_color.
            border_color (tuple, Optional): Sets color of border, using RGB values. Defaults to ``light_color``.
        """
        self._scale = scale
        self._border = border
        self._dark_color = dark_color
        self._light_color = light_color
        self._data_dark_color = data_dark_color or dark_color
        self._data_light_color = data_light_color or light_color
        self._finder_dark_color = finder_dark_color or dark_color
        self._finder_light_color = finder_light_color or light_color
        self._border_color = border_color or light_color

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with QR code parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        # The data, finder, and border colors default to the dark or light color. They join the
        # identity only when they differ from it, so equivalent configurations, including the
        # default one, keep their existing hash.
        return self._create_identifier(
            params={
                "scale": self._scale,
                "border": self._border,
                "dark_color": self._dark_color,
                "light_color": self._light_color,
                "data_dark_color": self._data_dark_color if self._data_dark_color != self._dark_color else None,
                "data_light_color": self._data_light_color if self._data_light_color != self._light_color else None,
                "finder_dark_color": self._finder_dark_color if self._finder_dark_color != self._dark_color else None,
                "finder_light_color": (
                    self._finder_light_color if self._finder_light_color != self._light_color else None
                ),
                "border_color": self._border_color if self._border_color != self._light_color else None,
            }
        )

    def _render_and_save_qr(self, *, prompt: str, output_path: str) -> None:
        """
        Generate the QR code image and write it to ``output_path``.

        Args:
            prompt (str): The text to encode into the QR code.
            output_path (str): The destination file path.
        """
        qr = segno.make_qr(prompt)
        qr.save(
            output_path,
            scale=self._scale,
            border=self._border,
            dark=self._dark_color,
            light=self._light_color,
            data_dark=self._data_dark_color,
            data_light=self._data_light_color,
            finder_dark=self._finder_dark_color,
            finder_light=self._finder_light_color,
            quiet_zone=self._border_color,
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt to a QR code image.

        Args:
            prompt (str): The prompt to be converted.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing filename of the converted QR code image.

        Raises:
            ValueError: If the input type is not supported or if the prompt is empty.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")
        if prompt.strip() == "":
            raise ValueError("Please provide valid text value")
        # A serializer caches its file path after the first call, so build one per conversion
        # to give every image a unique filename.
        img_serializer = data_serializer_factory(category="prompt-memory-entries", data_type="image_path")
        img_serializer_file = str(await img_serializer.get_data_filename_async())

        # QR encoding and synchronous disk save block the event loop, so run them in a worker thread.
        await asyncio.to_thread(self._render_and_save_qr, prompt=prompt, output_path=img_serializer_file)
        return ConverterResult(output_text=img_serializer_file, output_type="image_path")
