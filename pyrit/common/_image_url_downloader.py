# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import errno
import ipaddress
import socket
from collections.abc import Mapping

import aiohttp

_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_DOWNLOAD_TIMEOUT = aiohttp.ClientTimeout(total=30)
_READ_CHUNK_BYTES = 64 * 1024
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


def _create_public_socket(addr_info: aiohttp.AddrInfoType) -> socket.socket:
    """
    Create a socket for a connection attempt, refusing non-public destination addresses.

    aiohttp calls this for every address it connects to, including redirect hops and resolved
    hostnames, so the address checked is the address connected to.

    Args:
        addr_info (aiohttp.AddrInfoType): The address info for the connection attempt.

    Returns:
        socket.socket: A new socket for the connection attempt.

    Raises:
        OSError: If the destination address is not publicly routable.
    """
    family, type_, proto, _, address = addr_info
    ip = ipaddress.ip_address(address[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    elif isinstance(ip, ipaddress.IPv6Address) and ip in _NAT64_WELL_KNOWN_PREFIX:
        ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    site_local = isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local
    if not ip.is_global or ip.is_multicast or ip.is_reserved or site_local:
        raise OSError(errno.EACCES, f"Refusing to connect to non-public address {address[0]}")
    return socket.socket(family=family, type=type_, proto=proto)


async def _read_limited_body_async(response: aiohttp.ClientResponse) -> bytes:
    """
    Read a response body, failing once it exceeds the maximum image size.

    Args:
        response (aiohttp.ClientResponse): The response to read.

    Returns:
        bytes: The response body.

    Raises:
        RuntimeError: If the body is larger than the maximum image size.
    """
    body = bytearray()
    async for chunk in response.content.iter_chunked(_READ_CHUNK_BYTES):
        body.extend(chunk)
        if len(body) > _MAX_IMAGE_BYTES:
            raise RuntimeError(f"Image at URL {response.url} exceeds the {_MAX_IMAGE_BYTES} byte limit")
    return bytes(body)


async def _download_image_from_url_async(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_seconds: float | None = None,
    allow_redirects: bool = True,
) -> bytes:
    """
    Download image data from a URL and return it as bytes.

    Only publicly routable addresses are contacted (including every redirect hop), the
    download is time-limited, and the body is capped at ``_MAX_IMAGE_BYTES``.

    Args:
        url (str): The URL to download the image from.
        headers (Mapping[str, str] | None): Optional HTTP headers to send with the request.
        timeout_seconds (float | None): Optional total timeout in seconds. Defaults to
            ``_DOWNLOAD_TIMEOUT``.
        allow_redirects (bool): Whether to follow redirects. Defaults to ``True``.

    Returns:
        bytes: The content of the image as bytes.

    Raises:
        RuntimeError: If an aiohttp client error or timeout occurs during the download process, the
            response is not successful (including an unfollowed redirect), the destination is not
            publicly routable, or the body exceeds the size limit.
    """
    timeout = _DOWNLOAD_TIMEOUT if timeout_seconds is None else aiohttp.ClientTimeout(total=timeout_seconds)
    try:
        async with (
            aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(socket_factory=_create_public_socket),
                timeout=timeout,
            ) as session,
            session.get(url, headers=headers, allow_redirects=allow_redirects) as response,
        ):
            response.raise_for_status()
            if response.status >= 300:
                raise RuntimeError(f"Unexpected HTTP status {response.status} downloading content from URL {url}")
            return await _read_limited_body_async(response)
    except (aiohttp.ClientError, TimeoutError) as e:
        raise RuntimeError(f"Failed to download content from URL {url}: {str(e)}") from e
