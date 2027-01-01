# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared image-fetch-and-cache helper for multimodal seed-dataset loaders.

Multiple loaders under ``pyrit.datasets.seed_datasets.remote`` need to
download an image from a URL (or write bytes already in hand), persist it
under the ``seed-prompt-entries`` cache, and return the local path while
skipping the network call on a cache hit. This module centralizes that
logic so individual loaders only need to construct the appropriate filename.
"""

import logging
from collections.abc import Mapping
from pathlib import Path

from pyrit.common._image_url_downloader import _download_image_from_url_async
from pyrit.memory import data_serializer_factory

logger = logging.getLogger(__name__)


async def fetch_and_cache_image_async(
    *,
    filename: str,
    image_url: str | None = None,
    image_bytes: bytes | None = None,
    log_prefix: str = "image-cache",
    request_headers: Mapping[str, str] | None = None,
    request_timeout: float | None = None,
    follow_redirects: bool = False,
) -> str:
    """
    Fetch (or accept) image bytes and cache them under ``seed-prompt-entries``.

    The serializer reserves the same storage path for lookup and writing.
    Cache hits skip both the network fetch and the write.

    Exactly one of ``image_url`` or ``image_bytes`` must be provided. When
    ``image_bytes`` is supplied, the network is never contacted regardless of
    whether ``image_url`` is also provided.

    Args:
        filename (str): On-disk filename for the cached image, including
            extension (e.g. ``"harmbench_<id>.png"``). The caller controls this
            so per-loader naming and existing cache files stay intact.
        image_url (str | None): URL to fetch the image from. Required when
            ``image_bytes`` is not provided.
        image_bytes (bytes | None): Raw image bytes (e.g. extracted from a PIL
            image). When provided, no network request is made.
        log_prefix (str): Short tag prepended to warning log messages
            (e.g. ``"HarmBench-Multimodal"``) so existing log output stays
            recognizable per-loader.
        request_headers (Mapping[str, str] | None): Optional HTTP headers to
            send with the request (only used when fetching from ``image_url``).
        request_timeout (float | None): Optional total request timeout in seconds.
        follow_redirects (bool): Whether to follow redirects. Every hop is
            restricted to publicly routable addresses. Defaults to ``False``.

    Returns:
        str: Storage path or Blob URL of the cached image.

    Raises:
        ValueError: If the filename is unsafe or neither ``image_url`` nor ``image_bytes`` is provided.
        RuntimeError: If the serializer's underlying memory is not properly
            configured (``results_path`` or ``results_storage_io`` missing), or
            the download fails, targets a non-public address, or exceeds the
            size limit.
        Exception: Any error raised by ``serializer.save_data_async`` is
            propagated so callers can catch and skip individual rows.
    """
    if image_bytes is None and not image_url:
        raise ValueError("fetch_and_cache_image_async requires either image_url or image_bytes")

    extension = Path(filename).suffix.lstrip(".") or None

    serializer = data_serializer_factory(
        category="seed-prompt-entries",
        data_type="image_path",
        extension=extension,
    )

    results_path = serializer._memory.results_path
    results_storage_io = serializer._memory.results_storage_io
    if not results_path or results_storage_io is None:
        raise RuntimeError(
            f"[{log_prefix}] Serializer memory is not properly configured: "
            "results_path and results_storage_io must be set."
        )

    serializer.value = str(await serializer.get_data_filename_async(file_name=filename))

    try:
        if await results_storage_io.path_exists_async(serializer.value):
            return serializer.value
    except Exception as e:
        logger.warning(f"[{log_prefix}] Failed to check if cached image {filename} exists: {e}")

    if image_bytes is None:
        # image_url is guaranteed non-empty by the validation above when image_bytes is None.
        assert image_url is not None
        image_bytes = await _download_image_from_url_async(
            image_url,
            headers=request_headers,
            timeout_seconds=request_timeout,
            allow_redirects=follow_redirects,
        )

    await serializer.save_data_async(data=image_bytes)

    return str(serializer.value)
