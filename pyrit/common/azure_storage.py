# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Lightweight Azure Storage URI helpers."""

import re
from urllib.parse import ParseResult, parse_qs, urlparse

from pyrit.common.azure_endpoint import parse_azure_endpoint

# A scheme followed by "://" and everything up to whitespace, so a quote can't end a URL before its query.
# A scheme starts only where one can't continue from the character before it, such as after "_" or a
# space, and is at most 32 characters, so each run of scheme characters is scanned once and long text stays fast.
_URL_IN_TEXT = re.compile(r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]{0,31}://\S+")
# The signature of a SAS token, which can also appear in text without a scheme.
_SAS_SIGNATURE = re.compile(r"(?i)\bsig=[^&\s]+")


def parse_azure_blob_uri(value: str) -> ParseResult | None:
    """
    Validate the Azure Blob authority, leaving path requirements to the caller.

    Args:
        value (str): URI to validate.

    Returns:
        ParseResult | None: The HTTPS URI for a known Blob host without user info or an explicit port, or None.
    """
    return parse_azure_endpoint(
        endpoint=value,
        hostname_suffixes=(
            ".blob.core.windows.net",
            ".blob.core.chinacloudapi.cn",
            ".blob.core.usgovcloudapi.net",
            ".blob.core.cloudapi.de",
        ),
        allow_explicit_https_port=False,
    )


def is_azure_blob_uri(value: str, *, min_path_segments: int = 1) -> bool:
    """
    Return whether a value is a trusted Azure Blob Storage HTTPS URI.

    Args:
        value (str): URI to validate.
        min_path_segments (int): Minimum number of non-empty path segments. Defaults to 1.

    Returns:
        bool: True for a known Azure Blob authority without user info or an explicit port and with the required path.
    """
    parsed_uri = parse_azure_blob_uri(value)
    if parsed_uri is None:
        return False
    path_segments = [segment for segment in parsed_uri.path.split("/") if segment]
    return len(path_segments) >= min_path_segments


def has_sas_signature(value: str) -> bool:
    """
    Return whether a URI contains an Azure SAS signature parameter.

    Returns:
        bool: True when the query contains a non-empty ``sig`` parameter.
    """
    return bool(parse_qs(urlparse(value).query).get("sig"))


def redact_url_credentials(value: str) -> str:
    """
    Remove the user name and password, query parameters, and fragment from a URL for display or logging.

    Returns:
        str: The URL without them.
    """
    parsed = urlparse(value)
    return parsed._replace(netloc=parsed.netloc.rpartition("@")[2], query="", fragment="").geturl()


def redact_urls(text: str) -> str:
    """
    Remove the user name and password, query parameters, and fragment from every URL in a text.

    A query or user name can hold a credential, such as a SAS token. A URL that can't be parsed is
    hidden entirely, and a SAS signature is hidden wherever it appears.

    Returns:
        str: The text with each URL redacted.
    """

    def redact(match: re.Match[str]) -> str:
        try:
            return redact_url_credentials(match.group(0))
        except ValueError:
            return "<URL hidden>"

    return _SAS_SIGNATURE.sub("sig=<hidden>", _URL_IN_TEXT.sub(redact, text))
