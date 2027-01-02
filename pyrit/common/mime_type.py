# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from mimetypes import guess_extension, guess_type
from pathlib import Path
from urllib.parse import unquote, urlparse

_EXTENSION_TO_MIME_TYPE: dict[str, str] = {
    ".txt": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
    ".csv": "text/csv",
    ".md": "text/markdown",
    ".json": "application/json",
    ".jsonl": "application/jsonlines",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".xml": "application/xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".bmp": "image/bmp",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".ogv": "video/ogg",
    ".avi": "video/x-msvideo",
    ".pdf": "application/pdf",
    ".doc": "application/msword",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xls": "application/vnd.ms-excel",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".ppt": "application/vnd.ms-powerpoint",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".rtf": "application/rtf",
    ".zip": "application/zip",
    ".gz": "application/gzip",
    ".bz2": "application/x-bzip2",
    ".xz": "application/x-xz",
    ".bin": "application/octet-stream",
}
# The first extension listed for a MIME type wins, e.g. ".html" over ".htm".
_MIME_TYPE_TO_EXTENSION: dict[str, str] = {
    mime_type: extension for extension, mime_type in reversed(_EXTENSION_TO_MIME_TYPE.items())
}


def get_mime_type(file_path: str | Path) -> str | None:
    """
    Get the MIME type for a file path.

    Explicit PyRIT mappings take precedence over the platform MIME database.

    Args:
        file_path (str | Path): Input file path.

    Returns:
        str | None: MIME type if detectable; otherwise None.
    """
    extension = Path(file_path).suffix.casefold()
    if mime_type := _EXTENSION_TO_MIME_TYPE.get(extension):
        return mime_type

    mime_type, encoding = guess_type(file_path, strict=False)
    # For a compressed file such as "data.json.gz" or "archive.tgz", guess_type() returns the type of
    # the uncompressed content and the compression separately. The file's bytes are compressed, so
    # that type would be wrong.
    if encoding is not None:
        return "application/octet-stream"
    return mime_type


def get_file_mime_type(file_path: str | Path) -> str:
    """
    Get the MIME type a stored file is sent as.

    A storage URL is read by its path, so a query string does not hide the extension. A file
    whose type cannot be determined from its extension is sent as ``application/octet-stream``.

    Args:
        file_path (str | Path): The local path or storage URL of the file.

    Returns:
        str: The file's MIME type.
    """
    path = urlparse(file_path).path if isinstance(file_path, str) and "://" in file_path else file_path
    return get_mime_type(path) or "application/octet-stream"


def get_file_name(file_path: str | Path) -> str:
    """
    Get the name a stored file is sent under.

    A storage URL is read by its decoded path, so a query string such as a SAS token is dropped
    and ``my%20report.pdf`` is named ``my report.pdf``. A local path is used as is, so ``#``,
    ``?`` and ``;`` stay part of the name.

    Args:
        file_path (str | Path): The local path or storage URL of the file.

    Returns:
        str: The file's name, with its extension.
    """
    if isinstance(file_path, str) and "://" in file_path:
        return Path(unquote(urlparse(file_path).path)).name
    return Path(file_path).name


def get_file_extension(mime_type: str) -> str | None:
    """
    Get the file extension for a MIME type, the reverse of ``get_mime_type``.

    Explicit PyRIT mappings take precedence over the platform MIME database, which lacks
    types such as Word and Excel documents on some systems.

    Args:
        mime_type (str): The MIME type, such as ``application/pdf``.

    Returns:
        str | None: The extension with its leading dot, or None if the type is unknown.
    """
    mime_type = mime_type.split(";", 1)[0].strip().casefold()
    return _MIME_TYPE_TO_EXTENSION.get(mime_type) or guess_extension(mime_type, strict=False)
