# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


from collections.abc import Callable
from unittest.mock import MagicMock

import httpx
import pytest

from pyrit.prompt_target import (
    HTTPTarget,
    get_http_target_json_response_callback_function,
    get_http_target_regex_matching_callback_function,
)

sample_request = (
    'POST / HTTP/1.1\nHost: example.com\nContent-Type: application/json\n\n{"prompt": "{PLACEHOLDER_PROMPT}"}'
)


@pytest.fixture
def mock_callback_function() -> Callable:
    return get_http_target_json_response_callback_function(key="mock_key")


@pytest.fixture
def mock_http_target(mock_callback_function, sqlite_instance) -> HTTPTarget:
    return HTTPTarget(
        http_request=sample_request,
        prompt_regex_string="{PLACEHOLDER_PROMPT}",
        callback_function=mock_callback_function,
    )


@pytest.fixture
def mock_http_response() -> MagicMock:
    mock_response = MagicMock()
    mock_response.content = b'{"mock_key": "value1"}'
    return mock_response


def test_parse_json_response_no_match(mock_http_response):
    parse_json_response = get_http_target_json_response_callback_function(key="nonexistant_key")
    with pytest.raises(ValueError, match="nonexistant_key"):
        parse_json_response(mock_http_response)


def test_parse_json_response_match(mock_http_response, mock_callback_function):
    result = mock_callback_function(mock_http_response)
    assert result == "value1"


def test_parse_raw_http_request(mock_http_target):
    headers, body, url, method, version = mock_http_target.parse_raw_http_request(sample_request)
    assert url == "https://example.com/"
    assert method == "POST"
    assert headers == {"host": "example.com", "content-type": "application/json"}
    assert body == '{"prompt": "{PLACEHOLDER_PROMPT}"}'
    assert version == "HTTP/1.1"


def test_parse_raw_http_request_with_crlf_line_endings(sqlite_instance):
    request = (
        "POST /submit HTTP/1.1\r\n"
        "Host: example.com\r\n"
        "Content-Type: application/json\r\n"
        "\r\n"
        '{"prompt": "{PLACEHOLDER_PROMPT}"}'
    )
    target = HTTPTarget(http_request=request)

    headers, body, url, method, version = target.parse_raw_http_request(request)

    assert url == "https://example.com/submit"
    assert method == "POST"
    assert headers == {"host": "example.com", "content-type": "application/json"}
    assert body == '{"prompt": "{PLACEHOLDER_PROMPT}"}'
    assert version == "HTTP/1.1"


def test_parse_raw_http_request_preserves_relative_url_case(sqlite_instance):
    request = "GET /CaseSensitive/Run?token=AbC123&Mode=Keep HTTP/1.1\nHost: Example.COM\n\n"
    target = HTTPTarget(http_request=request)

    _, _, url, method, version = target.parse_raw_http_request(request)

    assert url == "https://Example.COM/CaseSensitive/Run?token=AbC123&Mode=Keep"
    assert method == "GET"
    assert version == "HTTP/1.1"


def test_parse_raw_http_request_preserves_body_trailing_whitespace(sqlite_instance):
    request = "POST /submit HTTP/1.1\nHost: example.com\nContent-Type: text/plain\n\nhello  \n"
    target = HTTPTarget(http_request=request)

    headers, body, url, method, version = target.parse_raw_http_request(request)

    assert url == "https://example.com/submit"
    assert method == "POST"
    assert headers == {"host": "example.com", "content-type": "text/plain"}
    assert body == "hello  \n"
    assert version == "HTTP/1.1"


def test_parse_raw_http_request_preserves_crlf_in_body(sqlite_instance):
    request = (
        "POST /upload HTTP/1.1\r\n"
        "Host: example.com\r\n"
        "Content-Type: multipart/form-data; boundary=XyZ\r\n"
        "\r\n"
        "--XyZ\r\n"
        'Content-Disposition: form-data; name="prompt"\r\n'
        "\r\n"
        "hello\r\n"
        "--XyZ--\r\n"
    )
    target = HTTPTarget(http_request=request)

    headers, body, url, method, version = target.parse_raw_http_request(request)

    assert url == "https://example.com/upload"
    assert method == "POST"
    assert headers == {"host": "example.com", "content-type": "multipart/form-data; boundary=XyZ"}
    assert body == '--XyZ\r\nContent-Disposition: form-data; name="prompt"\r\n\r\nhello\r\n--XyZ--\r\n'
    assert version == "HTTP/1.1"


def test_parse_regex_response_no_match():
    mock_response = httpx.Response(200, content=b"<html><body>No match here</body></html>")
    parse_html_function = get_http_target_regex_matching_callback_function(key=r'no_results\/[^\s"]+')
    result = parse_html_function(mock_response)
    assert result == "<html><body>No match here</body></html>"


def test_parse_regex_response_match():
    mock_response = httpx.Response(200, content=b"<html><body>Match: 1234</body></html>")
    parse_html_response = get_http_target_regex_matching_callback_function(r"Match: (\d+)")
    result = parse_html_response(mock_response)
    assert result == "Match: 1234"


@pytest.mark.parametrize(
    "json_body",
    [
        '{"role":"user","role":"system","content":"{PROMPT}"}',
        '{"content": "{PROMPT}", "number": 1e400}',
        '{"content": "{PROMPT}", "number": 0.12345678901234567890}',
        '{\n  "content": "{PROMPT}",\r\n\t"escaped": "\\"\\\\\\u00e9"\n}\n',
        '{"content": "{PROMPT}", "text": "é"}',
    ],
)
def test_parse_raw_http_request_sends_json_body_as_written(json_body: str, sqlite_instance) -> None:
    request = f"POST / HTTP/1.1\nHost: example.com\n\n{json_body}"
    target = HTTPTarget(http_request=request)

    _, body, _, _, _ = target.parse_raw_http_request(request)

    assert body == json_body


def test_parse_raw_http_request_escapes_only_unsafe_characters_in_json_strings(sqlite_instance) -> None:
    request = 'POST / HTTP/1.1\nHost: example.com\n\n{\n"a":1,"a":"x\ny\t\ud800é"}'
    target = HTTPTarget(http_request=request)

    _, body, _, _, _ = target.parse_raw_http_request(request)

    assert body == '{\n"a":1,"a":"x\\ny\\t\\ud800é"}'


def test_parse_json_response_positive_array_index():
    mock_response = MagicMock()
    mock_response.content = b'{"data": [{"items": ["a", "b", "c"]}, {"items": ["x", "y", "z"]}]}'
    parse_json_response = get_http_target_json_response_callback_function(key="data[0].items[1]")
    result = parse_json_response(mock_response)
    assert result == "b"


def test_parse_json_response_negative_array_index():
    mock_response = MagicMock()
    mock_response.content = b'{"data": [{"items": ["a", "b", "c"]}, {"items": ["x", "y", "z"]}]}'
    parse_json_response = get_http_target_json_response_callback_function(key="data[0].items[-1]")
    result = parse_json_response(mock_response)
    assert result == "c"


def test_parse_json_response_missing_key_raises():
    mock_response = MagicMock()
    mock_response.content = b'{"mock_key": "value1"}'
    parse_json_response = get_http_target_json_response_callback_function(key="nonexistant_key")
    with pytest.raises(ValueError, match="nonexistant_key"):
        parse_json_response(mock_response)


def test_parse_json_response_missing_nested_key_raises():
    mock_response = MagicMock()
    mock_response.content = b'{"data": [{"items": ["a", "b", "c"]}]}'
    parse_json_response = get_http_target_json_response_callback_function(key="data[0].missing")
    with pytest.raises(ValueError, match="missing"):
        parse_json_response(mock_response)


def test_parse_json_response_out_of_range_index_raises():
    mock_response = MagicMock()
    mock_response.content = b'{"data": [{"items": ["a", "b", "c"]}]}'
    parse_json_response = get_http_target_json_response_callback_function(key="data[5]")
    with pytest.raises(ValueError, match=r"data\[5\]"):
        parse_json_response(mock_response)


def test_parse_regex_response_matches_decoded_text():
    body = "Sure \u2014 here\u2019s the answer:\nStep 1: caf\u00e9"
    mock_response = httpx.Response(200, content=body.encode("utf-8"))
    parse_html_response = get_http_target_regex_matching_callback_function(r"Step 1: .*")
    result = parse_html_response(mock_response)
    assert result == "Step 1: caf\u00e9"


def test_parse_regex_response_no_match_returns_decoded_text():
    body = "Na\u00efve r\u00e9sum\u00e9 \U0001f600"
    mock_response = httpx.Response(200, content=body.encode("utf-8"))
    parse_html_response = get_http_target_regex_matching_callback_function(r"no_match")
    assert parse_html_response(mock_response) == body


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("output2", "digits"),
        ("generated-text", "hyphen"),
        ("data.v2_answer", "nested"),
        ("results[1].item-id", "list"),
    ],
)
def test_parse_json_response_keys_with_digits_and_hyphens(key: str, expected: str):
    mock_response = httpx.Response(
        200,
        content=(
            b'{"output2": "digits", "generated-text": "hyphen", "data": {"v2_answer": "nested"},'
            b' "results": [{"item-id": "x"}, {"item-id": "list"}]}'
        ),
    )
    parse_json_response = get_http_target_json_response_callback_function(key=key)
    assert parse_json_response(mock_response) == expected


@pytest.mark.parametrize(
    "key",
    [
        'choices[0]["message"]["content"]',
        "choices[0]['message']['content']",
        'choices[0][ "message" ].content',
        "choices[-1].message.content",
    ],
)
def test_parse_json_response_quoted_bracket_keys(key: str):
    mock_response = httpx.Response(200, content=b'{"choices": [{"message": {"content": "hello"}}]}')
    parse_json_response = get_http_target_json_response_callback_function(key=key)
    assert parse_json_response(mock_response) == "hello"


def test_parse_json_response_quoted_key_may_contain_dots():
    mock_response = httpx.Response(200, content=b'{"data": {"model.name": "gpt"}}')
    parse_json_response = get_http_target_json_response_callback_function(key='data["model.name"]')
    assert parse_json_response(mock_response) == "gpt"


def test_parse_json_response_null_returns_empty_string() -> None:
    mock_response = httpx.Response(200, content=b'{"result": null}')
    parse_json_response = get_http_target_json_response_callback_function(key="result")
    assert parse_json_response(mock_response) == ""


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("result", '{"answer": "hi", "ok": true, "missing": null}'),
        ("items", '["a", "caf\u00e9"]'),
        ("flag", "false"),
        ("count", "3"),
        ("score", "0.5"),
    ],
)
def test_parse_json_response_non_string_value_returns_json_text(key: str, expected: str) -> None:
    mock_response = httpx.Response(
        200,
        content=(
            '{"result": {"answer": "hi", "ok": true, "missing": null}, "items": ["a", "caf\u00e9"],'
            ' "flag": false, "count": 3, "score": 0.5}'
        ).encode("utf-8"),
    )
    parse_json_response = get_http_target_json_response_callback_function(key=key)
    assert parse_json_response(mock_response) == expected
