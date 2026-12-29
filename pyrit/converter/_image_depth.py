# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import numpy as np
from PIL import Image


def scale_16_bit_to_8_bit(image: Image.Image) -> Image.Image:
    """
    Scale a 16-bit grayscale image down to 8 bits, and return any other image unchanged.

    Pillow's own conversion clips instead of scaling, so every pixel above 255 out of 65535 becomes
    white. Call this before converting to an 8-bit mode such as ``L``, ``RGB`` or ``RGBA``, or before
    saving to a format without 16-bit pixels, such as JPEG or WEBP.

    Integer-mode (``I``) and float-mode (``F``) images are returned unchanged, because their pixels
    have no fixed range to scale from.

    Args:
        image (PIL.Image.Image): The image to scale.

    Returns:
        PIL.Image.Image: For 16-bit input, an ``L`` mode image, or ``LA`` when the image has a
            transparent color key. Otherwise the given image.
    """
    if not image.mode.startswith("I;16"):
        return image

    pixels = np.asarray(image)
    scaled = Image.fromarray(np.rint(pixels / 257).astype(np.uint8))
    # Keep the metadata, such as EXIF and the ICC profile, as Pillow's own conversion does.
    scaled.info = image.info.copy()
    # The color key is a 16-bit level, so match it before several levels share one 8-bit level.
    transparent_level = scaled.info.pop("transparency", None)
    if isinstance(transparent_level, int):
        scaled.putalpha(Image.fromarray(np.where(pixels == transparent_level, 0, 255).astype(np.uint8)))
    return scaled
