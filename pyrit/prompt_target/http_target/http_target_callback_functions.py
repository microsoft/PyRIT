# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import json
import re
from collections.abc import Callable
from typing import Any

import httpx


def get_http_target_json_response_callback_function(key: str) -> Callable[[httpx.Response], str]:
    """
    Determine proper parsing response function for an HTTP Request.

    Parameters:
        key (str): this is the path pattern to follow for parsing the output response
            (ie for AOAI this would be choices[0].message.content)
            (for BIC this needs to be a regex pattern for the desired output)

    Returns:
        Callable: proper output parsing response
    """

    def parse_json_http_response(response: httpx.Response) -> str:
        """
        Parse JSON outputs.

        Parameters:
            response (response): the HTTP Response to parse

        Returns:
            str: parsed output from response given a "key" path to follow. A string value is
                returned as is; any other value (object, array, number or boolean) is returned
                as JSON text.
        """
        json_response = json.loads(response.content)
        data_key = _fetch_key(data=json_response, key=key)
        if isinstance(data_key, str):
            return data_key
        # str() would give the Python repr (single quotes, True/None), which is not valid JSON.
        return json.dumps(data_key, ensure_ascii=False)

    return parse_json_http_response


def get_http_target_regex_matching_callback_function(
    key: str, url: str | None = None
) -> Callable[[httpx.Response], str]:
    """
    Get a callback function that parses HTTP responses using regex matching.

    Args:
        key (str): The regex pattern to use for parsing the response.
        url (str, Optional): The original URL to prepend to matches if needed.

    Returns:
        Callable: A function that parses responses using the provided regex pattern.
    """

    def parse_using_regex(response: httpx.Response) -> str:
        """
        Parse text outputs using regex.

        Parameters:
            url (optional str): the original URL if this is needed to get a full URL response back (ie BIC)
            key (str): this is the regex pattern to follow for parsing the output response
            response (response): the HTTP Response to parse

        Returns:
            str: parsed output from response given a regex pattern to follow
        """
        # Search the decoded text; str(response.content) would search the bytes repr (b'...'),
        # where non-ASCII characters and newlines appear as escape sequences.
        response_text = response.text
        re_pattern = re.compile(key)
        match = re.search(re_pattern, response_text)
        if match:
            if url:
                return url + match.group()
            return match.group()
        return response_text

    return parse_using_regex


_BRACKET_SEGMENT = r"""(?:\[\s*(?:"(?P<dq>[^"]+)"|'(?P<sq>[^']+)'|(?P<index>-?\d+))\s*\])"""
_BARE_SEGMENT = r"(?P<bare>[^.\[\]]+)"
_FIRST_SEGMENT_RE = re.compile(rf"(?:{_BARE_SEGMENT}|{_BRACKET_SEGMENT})")
_NEXT_SEGMENT_RE = re.compile(rf"(?:\.{_BARE_SEGMENT}|{_BRACKET_SEGMENT})")


def _parse_key_path(*, key: str) -> list[tuple[str, int | str]]:
    """
    Parse and validate a JSON key path expression into typed lookup segments.

    Args:
        key (str): Dot/bracket key path (for example ``choices[0]["message"].content``).

    Returns:
        list[tuple[str, int | str]]: Ordered ``("key", name)`` and ``("index", idx)`` segments.

    Raises:
        ValueError: If ``key`` is empty or contains malformed dot/bracket syntax.
    """
    if not key or not key.strip():
        raise ValueError(f"Invalid key path {key!r}: key path must not be empty.")

    segments: list[tuple[str, int | str]] = []
    pos = 0
    while pos < len(key):
        matcher = _FIRST_SEGMENT_RE if pos == 0 else _NEXT_SEGMENT_RE
        match = matcher.match(key, pos)
        if match is None:
            raise ValueError(f"Invalid key path {key!r}: unexpected syntax near position {pos}.")
        pos = match.end()
        if match.group("index") is not None:
            segments.append(("index", int(match.group("index"))))
        else:
            name = match.group("dq") or match.group("sq") or match.group("bare")
            segments.append(("key", name))
    return segments


def _fetch_key(*, data: Any, key: str) -> Any:
    """
    Fetch the answer from the HTTP JSON response based on the path.

    Args:
        data (Any): HTTP response JSON data.
        key (str): The key path to fetch the value.

    Returns:
        Any: The fetched value ("" when the resolved value is JSON null).

    Raises:
        ValueError: If ``key`` is malformed or any path segment is missing, so a
            misconfigured key surfaces immediately instead of silently returning
            the root payload or "".
    """
    segments = _parse_key_path(key=key)
    result: Any = data
    for kind, segment in segments:
        if kind == "key":
            assert isinstance(segment, str)
            if not isinstance(result, dict) or segment not in result:
                raise ValueError(f"Key path {key!r} not found in HTTP JSON response: missing segment {segment!r}.")
            result = result[segment]
        else:
            assert isinstance(segment, int)
            if not isinstance(result, list) or not -len(result) <= segment < len(result):
                raise ValueError(f"Key path {key!r} not found in HTTP JSON response: index [{segment}] out of range.")
            result = result[segment]
    if result is None:
        return ""
    return result
