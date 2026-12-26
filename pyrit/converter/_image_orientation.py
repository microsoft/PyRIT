# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def apply_exif_orientation(image: Image.Image) -> Image.Image:
    """
    Turn an image upright when its EXIF data says that the stored pixels are rotated or mirrored.

    Phones and cameras often store the pixels as the sensor read them and record how to display them in the EXIF
    Orientation tag. For most formats Pillow does not apply that tag when it decodes an image, and it does not write
    it when it saves one.

    Args:
        image (Image.Image): The opened image.

    Returns:
        Image.Image: The upright image, or the image as it was if its EXIF data cannot be processed.

    Raises:
        OSError: If the pixels cannot be decoded.
    """
    # Decode outside the try block, because a damaged image must still raise.
    image.load()
    try:
        return ImageOps.exif_transpose(image)
    except Exception as exc:
        # Pillow raises many exception types for malformed EXIF data, whose pixels are still usable.
        logger.warning(f"Could not apply the EXIF orientation of an image, using its stored orientation: {exc}")
        return image
