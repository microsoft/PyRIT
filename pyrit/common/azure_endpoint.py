# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Azure service endpoint validation without Azure SDK dependencies."""

import re
from urllib.parse import ParseResult, urlparse

_DNS_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")


def parse_azure_endpoint(
    *,
    endpoint: str | None,
    hostname_suffixes: tuple[str, ...],
    allow_explicit_https_port: bool = True,
    schemes: tuple[str, ...] = ("https",),
) -> ParseResult | None:
    """
    Parse a URL only if its scheme is allowed and its entire authority matches a trusted Azure service.

    Args:
        endpoint (str | None): URL to validate.
        hostname_suffixes (tuple[str, ...]): Service DNS suffixes, including the leading dot.
        allow_explicit_https_port (bool): Whether the authority may include ``:443``.
        schemes (tuple[str, ...]): Lowercase URL schemes the service accepts.

    Returns:
        ParseResult | None: The parsed URL, or None for a malformed or untrusted endpoint.
    """
    # urlparse silently strips leading spaces and some control characters.
    if not endpoint or endpoint.startswith(" ") or re.search(r"[\x00-\x1f\x7f]", endpoint):
        return None
    try:
        parsed = urlparse(endpoint)
    except ValueError:
        return None

    # Validate the entire authority as DNS labels so user info and stray port delimiters cannot be ignored.
    host = parsed.netloc.removesuffix(":443") if allow_explicit_https_port else parsed.netloc
    if parsed.scheme not in schemes or len(host) > 253 or not host.lower().endswith(hostname_suffixes):
        return None
    if not all(_DNS_LABEL.fullmatch(label) for label in host.split(".")):
        return None
    return parsed
