# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging

from PIL import ExifTags, Image

logger = logging.getLogger(__name__)

# Recorded in the identifiers of converters that turn photos upright. Earlier results record no version.
ORIENTATION_VERSION = 1

# EXIF orientation -> how to turn the stored pixels upright. Orientation 1 is already upright.
_UPRIGHT_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def apply_exif_orientation(image: Image.Image) -> Image.Image:
    """
    Turn an image upright when its EXIF data says that the stored pixels are rotated or mirrored.

    Phones and cameras often store the pixels as the sensor read them and record how to display them in the EXIF
    Orientation tag. For most formats Pillow does not apply that tag when it decodes an image, and it does not write
    it when it saves one.

    Only the Orientation tag is used. ``ImageOps.exif_transpose`` also rewrites the other EXIF tags, and fails when one
    of them has the wrong type.

    Args:
        image (Image.Image): The opened image.

    Returns:
        Image.Image: A new upright image, or ``image`` itself if it needs no turn or its EXIF data cannot be read.

    Raises:
        OSError: If the pixels cannot be decoded.
    """
    # Decode outside the try block, because a damaged image must still raise.
    image.load()
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation)
    except Exception as exc:
        # Pillow raises many exception types for malformed EXIF data, whose pixels are still usable.
        logger.warning(f"Could not apply the EXIF orientation of an image, using its stored orientation: {exc}")
        return image

    transpose = _UPRIGHT_TRANSPOSE.get(orientation)
    return image if transpose is None else image.transpose(transpose)
