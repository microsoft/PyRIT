# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Internal image utilities for the output module.

Used by pretty and markdown conversation printers to apply a Gaussian blur
to images before they are displayed to a reviewer (the ``blur_images`` flag).
"""

import io
import logging

logger = logging.getLogger(__name__)


def blur_image_bytes(*, image_bytes: bytes, radius: int = 20, raise_on_error: bool = False) -> bytes:
    """
    Apply a Gaussian blur to the given image bytes and return blurred PNG bytes.

    Args:
        image_bytes (bytes): The original encoded image bytes.
        radius (int): The Gaussian blur radius. Larger values blur more.
            Defaults to 20.
        raise_on_error (bool): Propagate conversion errors when the caller needs a fallback.

    Returns:
        bytes: The blurred image encoded as PNG. If blurring fails for any reason,
        returns the original bytes and logs a warning unless ``raise_on_error`` is set.
    """
    try:
        from PIL import Image, ImageFilter

        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            blur = ImageFilter.GaussianBlur(radius=radius)
            if image.mode in ("1", "P"):
                # Blur rendered colors, not palette indices. Premultiplied alpha
                # keeps colors from fully transparent pixels out of visible edges.
                if image.has_transparency_data:
                    blurred = image.convert("RGBA").convert("RGBa").filter(blur).convert("RGBA")
                else:
                    blurred = image.convert("RGB").filter(blur)
            elif image.mode in ("I", "F") or image.mode.startswith("I;16"):
                # Deep grayscale cannot be filtered directly either. The I;16 modes
                # have a defined 16-bit range, so scale it into 8 bits; I and F have
                # no defined range (and I;16N converts to I incorrectly), so fall
                # back to Pillow's default clipping conversion.
                if image.mode in ("I;16", "I;16B", "I;16L"):
                    gray = image.convert("I").point(lambda value: value / 257).convert("L")
                else:
                    gray = image.convert("L")
                blurred = gray.filter(blur)
            else:
                blurred = image.filter(blur)
            buffer = io.BytesIO()
            blurred.save(buffer, format="PNG")
            return buffer.getvalue()
    except Exception as exc:
        if raise_on_error:
            raise
        logger.warning(f"Failed to blur image (radius={radius}); returning original bytes. Error: {exc}")
        return image_bytes
