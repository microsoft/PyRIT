# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import io
from unittest.mock import patch

import pytest

from pyrit.common.cli_helpers import replace_unencodable_stdout


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ("strict", b"caf\xe9 ?"),
        ("surrogateescape", b"caf\xe9 ?"),
        ("backslashreplace", b"caf\xe9 \\U0001f64f"),
    ],
)
def test_replace_unencodable_stdout(errors: str, expected: bytes) -> None:
    buffer = io.BytesIO()
    with patch("sys.stdout", io.TextIOWrapper(buffer, encoding="cp1252", errors=errors)):
        replace_unencodable_stdout()
        print("café 🙏", end="", flush=True)
        assert buffer.getvalue() == expected


def test_replace_unencodable_stdout_ignores_streams_without_an_encoder() -> None:
    stdout = io.StringIO()
    with patch("sys.stdout", stdout):
        replace_unencodable_stdout()
        print("🙏", end="")
    assert stdout.getvalue() == "🙏"
