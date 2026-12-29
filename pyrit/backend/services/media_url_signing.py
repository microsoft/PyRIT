# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Expiring signatures for ``GET /api/media`` URLs.

Browsers load media through plain element requests that can't send the API's bearer token, so
the media URLs the API returns carry a signature that authenticates the request instead, like a
SAS on a blob URL. The key exists only in this process (the backend runs as one process), so a
restart invalidates earlier URLs and clients get new ones when they reload messages.
"""

import hashlib
import hmac
import secrets
import time
from urllib.parse import quote

from starlette.datastructures import QueryParams

MEDIA_ENDPOINT_PATH = "/api/media"

_SIGNING_KEY = secrets.token_bytes(32)
_VALIDITY_WINDOW_SECONDS = 3600


def _signature(*, path: str, expires: int) -> str:
    message = f"{path}\n{expires}".encode()
    return hmac.new(_SIGNING_KEY, message, hashlib.sha256).hexdigest()


def build_signed_media_url(path: str) -> str:
    """
    Return a ``GET /api/media`` URL for a stored file that is valid for one to two hours.

    The expiry is rounded to the validity window, so a file's URL stays the same for clients
    that poll messages and they don't reload unchanged media.

    Args:
        path (str): The stored file path.

    Returns:
        str: The signed media URL.
    """
    expires = (int(time.time()) // _VALIDITY_WINDOW_SECONDS + 2) * _VALIDITY_WINDOW_SECONDS
    signature = _signature(path=path, expires=expires)
    return f"{MEDIA_ENDPOINT_PATH}?path={quote(path)}&expires={expires}&signature={signature}"


def has_valid_media_signature(query_params: QueryParams) -> bool:
    """
    Return whether a media request carries an unexpired signature for the path it names.

    Args:
        query_params (QueryParams): The media request's query parameters.

    Returns:
        bool: Whether the signature matches the requested path and has not expired.
    """
    path = query_params.get("path")
    signature = query_params.get("signature")
    try:
        expires = int(query_params.get("expires", ""))
    except ValueError:
        return False
    if path is None or signature is None or expires < time.time():
        return False
    return hmac.compare_digest(signature.encode(), _signature(path=path, expires=expires).encode())
