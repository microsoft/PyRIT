# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.common import get_file_mime_type, get_file_name
from pyrit.memory.storage.serializers import DataTypeSerializer, data_serializer_factory

# Supported image formats for OpenAI vision models.
# Animated GIFs are accepted, but only the first frame is processed.
# https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/gpt-with-vision
OPENAI_VISION_SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".webp", ".gif"]


async def convert_local_image_to_data_url_async(image_path: str) -> str:
    """
    Convert a stored image to a data URL encoded in base64.

    Args:
        image_path (str): The local path or storage URL of the image file.

    Returns:
        str: A string containing the MIME type and the base64-encoded data of the image, formatted as a data URL.

    Raises:
        FileNotFoundError: If no file is found at the specified `image_path`.
        ValueError: If the image format is unsupported.
    """
    # Keep the original storage URL for the read, but not for format detection.
    image_name = get_file_name(image_path)
    ext = DataTypeSerializer.get_extension(image_name)
    if ext is None or ext.lower() not in OPENAI_VISION_SUPPORTED_IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image format: {ext}. Supported formats are: {OPENAI_VISION_SUPPORTED_IMAGE_FORMATS}"
        )

    mime_type = get_file_mime_type(image_name)

    image_serializer = data_serializer_factory(
        category="prompt-memory-entries", value=image_path, data_type="image_path", extension=ext
    )
    base64_encoded_data = await image_serializer.read_data_base64_async()
    # OpenAI API accepts base64-encoded images.
    return f"data:{mime_type};base64,{base64_encoded_data}"


async def convert_local_file_to_data_url_async(file_path: str) -> str:
    """
    Convert a stored file to a base64 data URL.

    The MIME type comes from the file extension; a file whose type cannot be
    determined is sent as ``application/octet-stream``. Providers decide by this
    MIME type, so targets check it against ``TargetCapabilities.input_file_types``
    before sending.

    Args:
        file_path (str): The local path or storage URL of the file.

    Returns:
        str: A ``data:<mime type>;base64,<data>`` URL.

    Raises:
        FileNotFoundError: If no file is found at ``file_path``.
    """
    mime_type = get_file_mime_type(file_path)

    file_serializer = data_serializer_factory(
        category="prompt-memory-entries",
        value=file_path,
        data_type="binary_path",
        extension=DataTypeSerializer.get_extension(file_path),
    )
    base64_encoded_data = await file_serializer.read_data_base64_async()
    return f"data:{mime_type};base64,{base64_encoded_data}"
