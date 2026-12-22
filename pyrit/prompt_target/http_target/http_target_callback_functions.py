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


def _fetch_key(*, data: dict[str, Any], key: str) -> Any:
    """
    Fetch the answer from the HTTP JSON response based on the path.

    Args:
        data (dict[str, Any]): HTTP response data.
        key (str): The key path to fetch the value.

    Returns:
        Any: The fetched value ("" when the resolved value is JSON null).

    Raises:
        ValueError: If any path segment is missing, so a misconfigured key
            surfaces immediately instead of silently degrading to "".
    """
    # A key segment is a quoted bracket lookup, or any run of characters other than
    # ".", "[" and "]", so keys such as "output2" or "generated-text" are kept whole.
    pattern = re.compile(r"\[\s*[\"']([^\"']+)[\"']\s*\]|([^.\[\]]+)|\[(-?\d+)\]")
    keys = pattern.findall(key)
    result: Any = data
    for quoted_part, key_part, index_part in keys:
        name = quoted_part or key_part
        if name:
            if not isinstance(result, dict) or name not in result:
                raise ValueError(f"Key path {key!r} not found in HTTP JSON response: missing segment {name!r}.")
            result = result[name]
        elif index_part:
            index = int(index_part)
            if not isinstance(result, list) or not -len(result) <= index < len(result):
                raise ValueError(
                    f"Key path {key!r} not found in HTTP JSON response: index [{index_part}] out of range."
                )
            result = result[index]
    if result is None:
        return ""
    return result
